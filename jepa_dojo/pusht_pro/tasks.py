"""Benchmark tasks: where things start, where the block should end up, and when it counts as solved.

A task is a start scene (pusher position, block pose) and a goal scene (pusher position, block pose).
The method sees the goal only as an image of the goal scene, with the pusher in it and no green
outline. Only the block's pose decides success; where the pusher ends up does not matter.

    tasks = sample_tasks(1000, seed=0)              # dict of tensors, see sample_tasks
    goal_images = Renderer(224).render(tasks["goal_pusher"], tasks["goal_block"])
    judge = Judge(tasks["goal_block"])
    for t in range(time_limit):
        ...step the sim...
        judge.update(block_pose)                    # judge.solved, judge.solved_at
"""
from __future__ import annotations

import math

import torch

from . import sim as S

# Success: the block's centre of mass within POS_TOL px and its angle within ANGLE_TOL of the goal,
# for HOLD consecutive steps (1 s at 10 Hz), so a lucky pass-through doesn't count.
POS_TOL = 20.0
ANGLE_TOL = math.radians(20.0)
HOLD = 10

# Valid setups: the T fully on the table, the pusher clear of the T, and a start that is clearly not
# solved already (at least twice the tolerance away in position or angle).
WALL_CLEARANCE = 1.0          # px between the T's corners and the walls
PUSHER_CLEARANCE = 2.0        # px between the pusher's edge and the T
MIN_POS = 2 * POS_TOL
MIN_ANGLE = 2 * ANGLE_TOL

# Every episode stops at TIME_LIMIT steps, solved or not, so no episode runs forever. The grader
# enforces it, plus a wall-clock budget per episode so a slow method can't hang a run (a timeout counts as
# unsolved and is reported). 300 steps (30 s): the true-physics planner (expert.py, 256 tasks) solves in a
# median 29 steps, 90% within 45, longest 141, so this is ~10x the median with room to spare.
TIME_LIMIT = 300


def wrap_angle(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def pose_error(block_pose, goal_pose, sim=None):
    """Distance between centres of mass (px) and absolute angle difference (rad), per env."""
    sim = sim or S.PushTSim(1, device=block_pose.device)
    d = (sim.com_world(block_pose) - sim.com_world(goal_pose)).norm(dim=-1)
    return d, wrap_angle(block_pose[:, 2] - goal_pose[:, 2]).abs()


def _random_blocks(n, g, sim):
    """n block poses with the whole T on the table, uniform over position and angle."""
    out = torch.empty(0, 3)
    lo, hi = S.WALL_LO + WALL_CLEARANCE, S.WALL_HI - WALL_CLEARANCE
    while out.shape[0] < n:
        m = 2 * (n - out.shape[0]) + 64
        pose = torch.cat([lo + torch.rand(m, 2, generator=g) * (hi - lo),
                          torch.rand(m, 1, generator=g) * 2 * math.pi], 1)
        c = sim.world_corners(pose)
        ok = ((c >= lo) & (c <= hi)).all(-1).all(-1)
        out = torch.cat([out, pose[ok]])
    return out[:n]


def _random_pushers(blocks, g, sim):
    """One pusher position per block: anywhere on the table, clear of that block."""
    n = blocks.shape[0]
    lo, hi = S.WALL_LO + S.PUSHER_RADIUS, S.WALL_HI - S.PUSHER_RADIUS
    out = torch.empty(n, 2)
    todo = torch.arange(n)
    while todo.numel():
        p = lo + torch.rand(todo.numel(), 2, generator=g) * (hi - lo)
        gap, _, _ = sim._pusher_box_contacts(p, blocks[todo])
        ok = gap.min(1).values >= PUSHER_CLEARANCE
        out[todo[ok]] = p[ok]
        todo = todo[~ok]
    return out


def sample_tasks(n, seed):
    """n valid tasks from a seed (same seed, same tasks). Everything is uniform over the table.

    Returns a dict of CPU float32 tensors:
      start_pusher [n,2], start_block [n,3], goal_pusher [n,2], goal_block [n,3],
      dist [n] (px between the start and goal centres of mass), turn [n] (rad, 0..pi).
    """
    g = torch.Generator().manual_seed(seed)
    sim = S.PushTSim(1)
    start, goal = torch.empty(0, 3), torch.empty(0, 3)
    while start.shape[0] < n:
        m = n - start.shape[0] + 64
        a, b = _random_blocks(m, g, sim), _random_blocks(m, g, sim)
        d, turn = pose_error(a, b, sim)
        ok = (d >= MIN_POS) | (turn >= MIN_ANGLE)
        start, goal = torch.cat([start, a[ok]]), torch.cat([goal, b[ok]])
    start, goal = start[:n], goal[:n]
    d, turn = pose_error(start, goal, sim)
    return {"start_pusher": _random_pushers(start, g, sim), "start_block": start,
            "goal_pusher": _random_pushers(goal, g, sim), "goal_block": goal,
            "dist": d, "turn": turn}


class Judge:
    """Tracks success for a batch of tasks, one call per control step.

    solved[i] becomes True the step the block has been within tolerance of its goal for HOLD
    consecutive steps; solved_at[i] is that step count (time to solve), -1 while unsolved.
    Once solved, a task stays solved (the episode can end there).
    """

    def __init__(self, goal_block, hold=HOLD, pos_tol=POS_TOL, angle_tol=ANGLE_TOL):
        self.goal = goal_block
        self.hold, self.pos_tol, self.angle_tol = hold, pos_tol, angle_tol
        self.sim = S.PushTSim(1, device=goal_block.device)
        n = goal_block.shape[0]
        self.streak = torch.zeros(n, dtype=torch.long, device=goal_block.device)
        self.solved = torch.zeros(n, dtype=torch.bool, device=goal_block.device)
        self.solved_at = torch.full((n,), -1, dtype=torch.long, device=goal_block.device)
        self.steps = 0

    def update(self, block_pose):
        self.steps += 1
        d, turn = pose_error(block_pose, self.goal, self.sim)
        inside = (d <= self.pos_tol) & (turn <= self.angle_tol)
        self.streak = torch.where(inside, self.streak + 1, torch.zeros_like(self.streak))
        new = (self.streak >= self.hold) & ~self.solved
        self.solved_at[new] = self.steps
        self.solved |= new
        return self.solved
