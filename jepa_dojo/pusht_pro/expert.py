"""A planner that uses the true physics: the expert for demos and the "roughly best possible" reference.

It knows the real simulator and the goal block pose (not the goal image), so it is a cheat by design.
It is used for three things:
  - expert demos (episodes that reach a goal, saved like the play data),
  - the true-physics reference score next to a method's score,
  - how long tasks take, which sets the benchmark's time limit, and which tasks it can't solve
    (unsolved by this planner, not proven impossible).

Method: receding-horizon cross-entropy search (CEM). Every `repeat` steps it samples `samples`
action sequences per task (`horizon` decisions, each held for `repeat` steps), rolls them all out in
the true simulator at once, keeps the best `elites`, refits, `iters` times, then executes the first
decision. Cost = pose error along the rollout + extra weight on its end, plus a small pull of the
pusher toward the block so it has a reason to make contact when far away, minus a bonus for ending
well inside the success tolerance (without it the planner stalled ~21 px out, angle already right).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass

import torch

from . import sim as S
from . import tasks as T

ANGLE_PX = 60.0               # 1 rad of angle error costs like 60 px (20 deg ~ 21 px, matching the tolerance)


@dataclass
class PlannerConfig:
    samples: int = 256
    horizon: int = 8          # decisions
    repeat: int = 3           # steps each decision is held (lookahead = horizon * repeat steps)
    iters: int = 4
    elites: int = 24
    std: float = 0.7
    end_weight: float = 2.0
    reach_weight: float = 0.2
    inside_bonus: float = 50.0   # cost drop for ending inside the success tolerance (an otherwise flat last few px)


def pose_cost(com, angle, goal_com, goal_angle):
    return (com - goal_com).norm(dim=-1) + ANGLE_PX * T.wrap_angle(angle - goal_angle).abs()


class TrueSimPlanner:
    """fused=True scores each candidate in one kernel launch (WarpPushT.rollout: the whole rollout and this cost
    in-kernel) instead of a step launch plus torch cost ops per step. Same cost, rounded differently, so near-tied
    candidates can rank differently and searches diverge like a change of seed;
    off by default so default runs repeat earlier ones exactly."""

    def __init__(self, n_tasks, cfg=PlannerConfig(), device="cuda", seed=0, fused=False):
        from .warp_sim import WarpPushT
        self.B, self.cfg, self.device, self.fused = n_tasks, cfg, device, fused
        self.sim = WarpPushT(n_tasks * cfg.samples, device=device)
        self.ref = S.PushTSim(1, device=device)
        self.g = torch.Generator(device=device).manual_seed(seed)

    def rollout_cost(self, pos, vel, pose, goal, seqs):
        """pos/vel/pose/goal per task [B,..]; seqs [B,N,H,2] -> cost [B,N]."""
        c, B, N = self.cfg, self.B, self.cfg.samples
        if self.fused:
            cost = self.sim.rollout(pos, vel, pose, seqs.reshape(B * N, c.horizon, 2), repeat=c.repeat, goal=goal,
                                    end_weight=c.end_weight, reach_weight=c.reach_weight, inside_bonus=c.inside_bonus,
                                    in_pos=T.POS_TOL * 0.8, in_angle=T.ANGLE_TOL * 0.8, angle_px=ANGLE_PX)
            return cost.reshape(B, N)
        rep = lambda x: x.repeat_interleave(N, 0)
        p, v, q = rep(pos), rep(vel), rep(pose)
        g = rep(goal)
        g_com, g_ang = self.ref.com_world(g), g[:, 2]
        flat = seqs.reshape(B * N, c.horizon, 2)
        total = torch.zeros(B * N, device=self.device)
        reach = torch.zeros(B * N, device=self.device)
        steps = c.horizon * c.repeat
        for h in range(c.horizon):
            for _ in range(c.repeat):
                p, v, q = self.sim.step(p, v, q, flat[:, h])
                total += pose_cost(self.ref.com_world(q), q[:, 2], g_com, g_ang) / steps
                gap, _, _ = self.ref._pusher_box_contacts(p, q)
                reach += gap.min(1).values.clamp(min=0) / steps
        end = pose_cost(self.ref.com_world(q), q[:, 2], g_com, g_ang)
        d, turn = T.pose_error(q, g, self.ref)
        inside = ((d <= T.POS_TOL * 0.8) & (turn <= T.ANGLE_TOL * 0.8)).float()
        return (total + c.end_weight * end + c.reach_weight * reach - c.inside_bonus * inside).reshape(B, N)

    def plan(self, pos, vel, pose, goal, mean):
        """One CEM search from the current states. mean [B,H,2] warm start. Returns the refit mean."""
        c = self.cfg
        std = torch.full_like(mean, c.std)
        for _ in range(c.iters):
            noise = torch.randn(self.B, c.samples, c.horizon, 2, device=self.device, generator=self.g)
            seqs = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
            seqs[:, 0] = mean                                   # keep the current plan as a candidate
            cost = self.rollout_cost(pos, vel, pose, goal, seqs)
            idx = cost.topk(c.elites, dim=1, largest=False).indices
            el = torch.gather(seqs, 1, idx[:, :, None, None].expand(-1, -1, c.horizon, 2))
            mean, std = el.mean(1), el.std(1).clamp(min=0.05)
        return mean


def solve(tasks, cfg=PlannerConfig(), device="cuda", time_limit=600, seed=0, log_every=0, fused=False):
    """Run the planner on every task until it is solved or time runs out.

    Returns CPU tensors: pusher_pos [B,L+1,2], pusher_vel, block_pose [B,L+1,3], action [B,L,2],
    solved [B], solved_at [B] (steps, -1 if not), plus elapsed_s. L is the number of steps run.
    """
    from .warp_sim import WarpPushT
    B = tasks["start_block"].shape[0]
    planner = TrueSimPlanner(B, cfg, device, seed, fused=fused)
    real = WarpPushT(B, device=device)
    pos = tasks["start_pusher"].to(device)
    vel = torch.zeros_like(pos)
    pose = tasks["start_block"].to(device)
    goal = tasks["goal_block"].to(device)
    judge = T.Judge(goal)
    mean = torch.zeros(B, cfg.horizon, 2, device=device)
    P, V, Q, A = [pos.cpu()], [vel.cpu()], [pose.cpu()], []
    t0 = time.perf_counter()
    for t in range(time_limit):
        if t % cfg.repeat == 0:
            mean = planner.plan(pos, vel, pose, goal, mean)
            act = mean[:, 0].clone()
            mean = torch.cat([mean[:, 1:], torch.zeros_like(mean[:, :1])], 1)
        pos, vel, pose = real.step(pos, vel, pose, act)
        judge.update(pose)
        P.append(pos.cpu()), V.append(vel.cpu()), Q.append(pose.cpu()), A.append(act.cpu())
        if log_every and (t + 1) % log_every == 0:
            print(json.dumps({"step": t + 1, "solved": judge.solved.float().mean().item(),
                              "elapsed_s": round(time.perf_counter() - t0, 1)}), flush=True)
        if judge.solved.all():
            break
    return {"pusher_pos": torch.stack(P, 1), "pusher_vel": torch.stack(V, 1), "block_pose": torch.stack(Q, 1),
            "action": torch.stack(A, 1), "solved": judge.solved.cpu(), "solved_at": judge.solved_at.cpu(),
            "elapsed_s": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser(description="Run the true-physics planner on sampled tasks.")
    ap.add_argument("--tasks", type=int, default=64)
    ap.add_argument("--task-seed", type=int, default=100)
    ap.add_argument("--time-limit", type=int, default=600)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--config", default="{}", help='JSON overrides, e.g. {"samples": 512}')
    ap.add_argument("--out", default="")
    ap.add_argument("--fused", action="store_true", help="score candidates in one launch (TrueSimPlanner's fused)")
    a = ap.parse_args()
    cfg = PlannerConfig(**json.loads(a.config))
    tasks = T.sample_tasks(a.tasks, seed=a.task_seed)
    r = solve(tasks, cfg, a.device, a.time_limit, log_every=50, fused=a.fused)
    at = r["solved_at"][r["solved"]].float()
    q = lambda x: round(at.quantile(x).item()) if at.numel() else None
    summary = {"config": asdict(cfg), "fused": a.fused, "tasks": a.tasks, "task_seed": a.task_seed, "time_limit": a.time_limit,
               "solved": round(r["solved"].float().mean().item(), 3),
               "steps_median": q(0.5), "steps_p90": q(0.9), "steps_max": q(1.0),
               "elapsed_s": round(r["elapsed_s"], 1)}
    print(json.dumps(summary), flush=True)
    if a.out:
        torch.save({"tasks": tasks, "result": r, "summary": summary}, a.out)


if __name__ == "__main__":
    main()
