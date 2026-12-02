"""Play data: a curious explorer pokes the block around. No goals, no demos of reaching anything.

The explorer behaves a bit like a baby with a toy. Each move it either
  - pokes (75%): walks to a random spot around the block, then pushes through a random point of the
    block and overshoots, so pushes come from every side and offset (slides and spins), or
  - wanders (25%): walks to a random spot on the table (how the pusher moves on its own).
Each move has a random speed and a little noise. A move is abandoned after 40 steps.

One data set of 2,000 episodes x 200 steps (400k steps). The smaller sizes are its first episodes,
so the sizes are nested and a data-efficiency curve compares like with like:
    SIZES = {"25k": 125, "100k": 500, "400k": 2000 (default)} episodes

States and actions only (about 14 MB); the physics is exact, so any frame can be rendered from them.

    python -m jepa_dojo.pusht_pro.play --out play.pt          # ~40 s on a CPU
    data = torch.load(path); first_100k = {k: v[:SIZES["100k"]] for k, v in data["arrays"].items()}
"""
from __future__ import annotations

import argparse
import math
import time

import torch

from . import sim as S
from . import tasks as T

SIZES = {"25k": 125, "100k": 500, "400k": 2000}
LENGTH = 200
POKE = 0.75
MOVE_TIMEOUT = 40
SEED_OFFSET = 1_000_003          # play seeds never coincide with task seeds of the same number
# digest() of the default data set (2,000 episodes, seed 0) as generated on a CPU for the original results.
# On a GPU the physics agrees only to the last bits, so the digest differs there.
REFERENCE_DIGEST = "8d3a37dad7a5"


class CuriousExplorer:
    """Batched policy: act(pusher_pos, block_pose) -> relative actions in [-1, 1], shape [B,2]."""

    def __init__(self, batch, generator, poke=POKE):
        self.B, self.g, self.poke = batch, generator, poke
        self.ref = S.PushTSim(1)
        self.target = None

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.g)

    def _new_moves(self, pick, pos, com):
        n = int(pick.sum())
        if not n:
            return
        poke = self._rand(n) < self.poke
        ang = self._rand(n) * 2 * math.pi
        radius = 90 + self._rand(n) * 50
        c = com[pick]
        approach = c + radius[:, None] * torch.stack([ang.cos(), ang.sin()], 1)
        inner = c + (self._rand(n, 2) * 2 - 1) * 45                   # a point in or near the T
        through = approach + (inner - approach) * (1.2 + self._rand(n, 1) * 0.8)
        lo, hi = S.WALL_LO + S.PUSHER_RADIUS, S.WALL_HI - S.PUSHER_RADIUS
        wander = lo + self._rand(n, 2) * (hi - lo)
        self.target[pick] = torch.where(poke[:, None], approach, wander).clamp(lo, hi)
        self.through[pick] = through.clamp(lo, hi)
        self.phase[pick] = torch.where(poke, 1, 0)                     # 1 = approaching, then 2 = pushing
        self.speed[pick] = 0.3 + self._rand(n) * 0.7

    def act(self, pos, block_pose):
        if self.target is None:
            self.target, self.through = pos.clone(), pos.clone()
            self.phase = torch.zeros(self.B, dtype=torch.long)
            self.age = torch.zeros(self.B, dtype=torch.long)
            self.speed = torch.ones(self.B)
        com = self.ref.com_world(block_pose)
        self.age += 1
        done = ((self.target - pos).norm(dim=1) < 8) | (self.age > MOVE_TIMEOUT)
        push = done & (self.phase == 1)                                # approach reached: now push through
        self.target[push], self.phase[push] = self.through[push], 2
        self._new_moves(done & ~push, pos, com)
        self.age[done] = 0
        a = (self.target - pos) / S.ACTION_SCALE
        a = a / a.norm(dim=1, keepdim=True).clamp(min=1.0)
        a = a * self.speed[:, None] + 0.1 * (self._rand(self.B, 2) * 2 - 1)
        return a.clamp(-1, 1)


def generate(episodes, seed=0, length=LENGTH, device="cpu"):
    """Roll out the explorer. Returns {"arrays": {...}, "meta": {...}} with float32 CPU tensors:
    pusher_pos [E,L+1,2], pusher_vel [E,L+1,2], block_pose [E,L+1,3], action [E,L,2]."""
    from .warp_sim import WarpPushT
    g = torch.Generator().manual_seed(seed + SEED_OFFSET)
    ref = S.PushTSim(1)
    block = T._random_blocks(episodes, g, ref)
    pos = T._random_pushers(block, g, ref)
    vel = torch.zeros_like(pos)
    sim = WarpPushT(episodes, device=device)
    explorer = CuriousExplorer(episodes, g)
    P, V, Q, A = [pos], [vel], [block], []
    for _ in range(length):
        a = explorer.act(pos, block)
        pos, vel, block = (x.cpu() for x in sim.step(pos.to(device), vel.to(device), block.to(device), a.to(device)))
        P.append(pos), V.append(vel), Q.append(block), A.append(a)
    arrays = {"pusher_pos": torch.stack(P, 1), "pusher_vel": torch.stack(V, 1),
              "block_pose": torch.stack(Q, 1), "action": torch.stack(A, 1)}
    meta = {"seed": seed, "episodes": episodes, "length": length, "sizes": SIZES, "explorer": "curious",
            "poke": POKE, "mu": sim.mu, "control_hz": S.CONTROL_HZ}
    return {"arrays": arrays, "meta": meta}


def digest(arrays):
    import hashlib
    return hashlib.sha256(b"".join(arrays[k].contiguous().numpy().tobytes() for k in sorted(arrays))).hexdigest()[:12]


def stats(arrays):
    """Contact rate, how much the block moves, and pose coverage (8x8 positions x 8 angles)."""
    ref = S.PushTSim(1)
    E, L1 = arrays["block_pose"].shape[:2]
    pose = arrays["block_pose"].reshape(-1, 3)
    gap, _, _ = ref._pusher_box_contacts(arrays["pusher_pos"].reshape(-1, 2), pose)
    com = ref.com_world(pose).reshape(E, L1, 2)
    path = (com[:, 1:] - com[:, :-1]).norm(dim=-1).sum(1)
    turn = T.wrap_angle(arrays["block_pose"][:, 1:, 2] - arrays["block_pose"][:, :-1, 2]).abs().sum(1)
    xy = ((com.reshape(-1, 2) - S.WALL_LO) / (S.WALL_HI - S.WALL_LO) * 8).long().clamp(0, 7)
    an = (torch.remainder(pose[:, 2], 2 * math.pi) / (2 * math.pi) * 8).long().clamp(0, 7)
    cells = (xy[:, 0] * 64 + xy[:, 1] * 8 + an).unique().numel()
    return {"contact": round((gap.min(1).values < 1.0).float().mean().item(), 3),
            "moved_block": round((path > 20).float().mean().item(), 3),
            "block_path_px_median": round(path.median().item()),
            "turn_deg_median": round(math.degrees(turn.median().item())),
            "pose_cells_of_512": cells}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=SIZES["400k"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    t0 = time.perf_counter()
    data = generate(a.episodes, a.seed, device=a.device)
    data["meta"]["stats"] = {name: stats({k: v[:n] for k, v in data["arrays"].items()})
                             for name, n in SIZES.items() if n <= a.episodes}
    data["meta"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
    data["meta"]["digest"] = digest(data["arrays"])
    torch.save(data, a.out)
    print(data["meta"])
    if a.episodes == SIZES["400k"] and a.seed == 0 and a.device == "cpu":
        same = data["meta"]["digest"] == REFERENCE_DIGEST
        print("matches the reference play data" if same else
              f"differs from the reference play data ({REFERENCE_DIGEST}); different Warp or torch build?")


if __name__ == "__main__":
    main()
