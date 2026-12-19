"""The grader: runs a method on a task set and scores it. The method runs in its own process.

The method only ever sees images: the goal image once per task, then the current image each step. It
answers with actions. The grader owns the simulator, the tasks and the success rule, so the method
can't read the block pose or the goal pose, and can't change how it is judged.

Task sets (500 tasks each, fixed seeds, so everyone grades on the same tasks):
  dev   for trying things as often as you like
  test  for the numbers you report; don't tune on it

A method is a module with a `make_policy(n_envs, device[, arg])` function (arg = `--policy-arg`, e.g. a
checkpoint path) returning an object with
    reset(goal_images)  -> None        goal_images: uint8 tensor [B,H,W,3] (CPU)
    act(images)         -> actions     images: uint8 [B,H,W,3] (CPU); actions: float [B,2] in [-1, 1]
Images are 224 x 224 RGB, no goal outline. Actions are the standard relative pusher moves
(the commanded point moves by up to 100 px per step).

Every episode stops at the step limit (tasks.TIME_LIMIT = 300 steps), solved or not. If one `act` call
takes longer than `--step-timeout` seconds, or the whole run passes `--budget-s`, the episodes still
running count as unsolved and the result says so. If the method crashes, the run fails loudly. Actions
that aren't finite numbers count as 0 (and are counted in the result). If the method's process imports
the benchmark's internals, the result lists them under "privileged".

    python -m jepa_dojo.pusht_pro.grade --policy jepa_dojo.pusht_pro.policies.do_nothing --split dev
    python -m jepa_dojo.pusht_pro.grade --policy mylab.policy --policy-arg ckpt.pt --split test --out results.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp

from . import method_process as M
from . import sim as S
from . import tasks as T

SEEDS = {"dev": 12345, "test": 20261201}
N_TASKS = 500
PRECISIONS = (5, 1)  # optional exercise, in table pixels and degrees
# sha256 prefixes of the full 500-task sets: a changed task generator shows up as a different digest.
DIGESTS = {"dev": "a59d7b7b2901", "test": "3ccbb0b6d3c8"}


DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _digest(tasks):
    return hashlib.sha256(b"".join(tasks[k].numpy().tobytes() for k in sorted(tasks))).hexdigest()[:12]


def task_set(split, n=N_TASKS, seed=None):
    """The first n tasks of a split, or of any seed. Returns (tasks, digest).

    The dev and test sets are read from data/{split}.npz, so every machine grades the same tasks bit for bit
    (sampling them again from the seed can differ in the last bits on another platform's math library).
    Another seed is sampled on the spot."""
    if seed is None:
        if n > N_TASKS:
            raise ValueError(f"the {split} set has {N_TASKS} tasks")
        with np.load(os.path.join(DATA, f"{split}.npz")) as f:
            full = {k: torch.from_numpy(f[k].copy()) for k in f.files}
    else:
        # Draw at least the full set size and take the first n, so a small run's tasks are a prefix of the full
        # set's (sample_tasks' random stream depends on n).
        full = T.sample_tasks(max(n, N_TASKS), seed)
    tasks = {k: v[:n] for k, v in full.items()}
    return tasks, _digest(tasks)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


class TorchPushT:
    """sim.PushTSim behind WarpPushT's step interface. Readable and slow; the default grader uses Warp."""

    kernel = "torch"

    def __init__(self, batch, device="cpu"):
        self.sim = S.PushTSim(batch, device=device)

    def step(self, pos, vel, pose, actions):
        st = self.sim.step(S.PushTState(pos, vel, pose), actions)
        return st.pusher_pos, st.pusher_vel, st.block_pose


def make_sim(n, device, backend="warp"):
    if backend == "torch":
        return TorchPushT(n, device)
    from .warp_sim import WarpPushT
    return WarpPushT(n, device=device)


# ---------------------------------------------------------------- the method's process

class PolicyProcess:
    def __init__(self, module, n_envs, device, size, arg=None):
        ctx = mp.get_context("spawn")
        self.flags = []
        self.obs = torch.zeros(n_envs, size, size, 3, dtype=torch.uint8).share_memory_()
        self.goal = torch.zeros_like(self.obs).share_memory_()
        self.act = torch.zeros(n_envs, 2).share_memory_()
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=M.policy_worker, args=(module, n_envs, device, arg, self.obs, self.goal, self.act, child),
                                daemon=True)
        self.proc.start()
        self._wait(timeout=600)                       # loading a model can take a while

    def _wait(self, timeout):
        if not self.conn.poll(timeout):
            raise TimeoutError
        kind, payload = self.conn.recv()
        if kind == "error":
            raise RuntimeError("the method crashed:\n" + payload)
        self.flags = payload

    def call(self, cmd, timeout):
        self.conn.send((cmd, None))
        self._wait(timeout)

    def close(self):
        try:
            self.call("stop", 10)
        except Exception:
            pass
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.kill()


# ---------------------------------------------------------------- the run

def run(policy_module, split="dev", n=N_TASKS, device=None, step_timeout=60.0, budget_s=4 * 3600.0,
        time_limit=T.TIME_LIMIT, size=224, policy_arg=None, sim_backend="warp", seed=None, *, precision=None):
    """Run the benchmark, or a separate precision exercise with a tighter stopping rule."""
    if precision is not None and (type(precision) is not int or precision not in PRECISIONS):
        raise ValueError(f"precision must be one of {PRECISIONS} or None")
    from .render import Renderer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tasks, digest = task_set(split, n, seed)
    if sim_backend == "warp":
        print("note: the first run on a new device compiles the physics kernels, which takes a few minutes once",
              file=sys.stderr, flush=True)
    sim = make_sim(n, device, sim_backend)
    renderer = Renderer(size, device=device, chunk=128)
    pos = tasks["start_pusher"].to(device)
    vel = torch.zeros_like(pos)
    pose = tasks["start_block"].to(device)
    # Only the selected rule can stop a task. A standard hold must not mask later actions
    # in a precision run.
    goal = tasks["goal_block"].to(device)
    judge = (T.Judge(goal) if precision is None else
             T.Judge(goal, pos_tol=precision, angle_tol=math.radians(precision)))
    policy = PolicyProcess(policy_module, n, device, size, policy_arg)
    stopped_by, bad_actions = None, 0
    t0 = time.perf_counter()
    try:
        policy.goal.copy_(renderer.render(tasks["goal_pusher"].to(device), tasks["goal_block"].to(device)).cpu())
        policy.call("reset", step_timeout)
        for t in range(time_limit):
            policy.obs.copy_(renderer.render(pos, pose).cpu())
            try:
                policy.call("act", step_timeout)
            except TimeoutError:
                stopped_by = f"one step took over {step_timeout} s (at step {t})"
                break
            a = policy.act.to(device)
            bad_actions += int((~torch.isfinite(a)).sum())
            a = torch.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
            # Solved episodes are over: their pusher stops and nothing more is judged.
            a = torch.where(judge.solved[:, None], torch.zeros_like(a), a)
            pos, vel, pose = sim.step(pos, vel, pose, a)
            judge.update(pose)
            if judge.solved.all():
                break
            if time.perf_counter() - t0 > budget_s:
                stopped_by = f"run budget of {budget_s} s used up (at step {t + 1})"
                break
    finally:
        policy.close()
    r = summarize(tasks, judge, split if seed is None else f"seed {seed}", digest, n, time_limit, stopped_by,
                  time.perf_counter() - t0)
    r.update(privileged=policy.flags, nonfinite_actions=bad_actions, sim=sim.kernel if sim_backend == "torch" else f"warp-{sim.kernel}")
    if precision is not None:
        return {"exercise": "precision", "official": False, "position_px": precision, "angle_deg": precision,
                "hold_steps": judge.hold, "result": r}
    return r


def summarize(tasks, judge, split, digest, n, time_limit, stopped_by, elapsed):
    solved, at = judge.solved.cpu(), judge.solved_at.cpu()
    k = int(solved.sum())
    ref = S.PushTSim(1)
    c = ref.world_corners(tasks["goal_block"])
    wall = torch.stack([c[..., 0] - S.WALL_LO, S.WALL_HI - c[..., 0], c[..., 1] - S.WALL_LO, S.WALL_HI - c[..., 1]], -1).amin((-1, -2))
    turn_deg = tasks["turn"] * 180 / math.pi
    groups = {
        "move <100px": tasks["dist"] < 100, "move 100-200px": (tasks["dist"] >= 100) & (tasks["dist"] < 200),
        "move >=200px": tasks["dist"] >= 200, "turn <60deg": turn_deg < 60,
        "turn 60-120deg": (turn_deg >= 60) & (turn_deg < 120), "turn >=120deg": turn_deg >= 120,
        "goal near a wall (<30px)": wall < 30,
    }
    by = {name: {"n": int(m.sum()), "solved": round(solved[m].float().mean().item(), 3) if m.any() else None}
          for name, m in groups.items()}
    steps = at[solved].float()
    return {"split": split, "tasks": n, "task_set": digest, "solved": round(k / n, 3), "ci95": wilson(k, n),
            "steps_to_solve_median": steps.median().item() if k else None, "time_limit": time_limit,
            "by_difficulty": by, "stopped_early": stopped_by, "elapsed_s": round(elapsed, 1)}


def _version():
    try:
        from importlib.metadata import version
        return version("jepa-dojo")
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="module with make_policy(n_envs, device[, arg])")
    ap.add_argument("--policy-arg", default=None, help="passed to make_policy, e.g. a checkpoint path")
    ap.add_argument("--split", default="dev", choices=sorted(SEEDS))
    ap.add_argument("--seed", type=int, default=None, help="grade on another task seed instead of a split")
    ap.add_argument("--tasks", type=int, default=N_TASKS, help="first N tasks of the set (report full-set numbers)")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--sim", default="warp", choices=["warp", "torch"],
                    help="physics backend; report numbers from warp (torch is the slow readable reference)")
    ap.add_argument("--step-timeout", type=float, default=60.0)
    ap.add_argument("--budget-s", type=float, default=4 * 3600.0)
    ap.add_argument("--trained-on", default="", help='what the method learned from, e.g. "play 400k"')
    ap.add_argument("--note", default="")
    ap.add_argument("--precision", type=int, choices=PRECISIONS,
                    help="unofficial exercise: require this many table pixels and degrees for 10 consecutive steps")
    ap.add_argument("--out", default="", help="append one JSON line (precision exercises require a new file)")
    a = ap.parse_args()
    if a.precision is not None and a.out and os.path.exists(a.out):
        ap.error("--precision requires a new --out file to keep exercise results separate")
    r = run(a.policy, a.split, a.tasks, a.device, a.step_timeout, a.budget_s, policy_arg=a.policy_arg,
            sim_backend=a.sim, seed=a.seed, precision=a.precision)
    r = {"policy": a.policy, "policy_arg": a.policy_arg, "trained_on": a.trained_on, "note": a.note,
         "jepa_dojo": _version(), "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **r}
    print(json.dumps(r, indent=1), flush=True)
    result = r if a.precision is None else r["result"]
    if result["privileged"]:
        print(f"warning: the method imported the benchmark's internals: {result['privileged']}", file=sys.stderr)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "a" if a.precision is None else "x") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
