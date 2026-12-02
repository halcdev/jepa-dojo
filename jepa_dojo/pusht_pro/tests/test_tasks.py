"""Checks for task sampling and the success rule. Run: python -m pytest jepa_dojo/pusht_pro/tests -q"""
import math

import torch

from jepa_dojo.pusht_pro import sim as S
from jepa_dojo.pusht_pro import tasks as T
from jepa_dojo.pusht_pro.sim import PushTSim


def test_tasks_are_valid_and_repeatable():
    tasks = T.sample_tasks(2000, seed=0)
    sim = PushTSim(1)
    for blk, pus in (("start_block", "start_pusher"), ("goal_block", "goal_pusher")):
        c = sim.world_corners(tasks[blk])
        assert (c >= S.WALL_LO).all() and (c <= S.WALL_HI).all(), "T off the table"
        gap, _, _ = sim._pusher_box_contacts(tasks[pus], tasks[blk])
        assert (gap.min(1).values >= T.PUSHER_CLEARANCE - 1e-3).all(), "pusher overlaps the T"
        p = tasks[pus]
        assert (p >= S.WALL_LO + S.PUSHER_RADIUS).all() and (p <= S.WALL_HI - S.PUSHER_RADIUS).all()
    assert ((tasks["dist"] >= T.MIN_POS) | (tasks["turn"] >= T.MIN_ANGLE)).all(), "a task starts solved"
    again = T.sample_tasks(2000, seed=0)
    assert all(torch.equal(tasks[k], again[k]) for k in tasks)
    assert not torch.equal(tasks["start_block"], T.sample_tasks(2000, seed=1)["start_block"])


def test_tasks_cover_easy_to_hard():
    tasks = T.sample_tasks(2000, seed=0)
    d, turn = tasks["dist"], tasks["turn"]
    # Near and far, small and large turns, all well represented.
    for lo, hi in ((0, 100), (100, 200), (200, 1000)):
        assert ((d >= lo) & (d < hi)).float().mean() > 0.1
    for lo, hi in ((0, 60), (60, 120), (120, 181)):
        assert ((turn >= math.radians(lo)) & (turn < math.radians(hi))).float().mean() > 0.2


def test_judge_needs_a_hold():
    goal = torch.tensor([[256.0, 256.0, 0.0]])
    j = T.Judge(goal)
    far = torch.tensor([[400.0, 400.0, 0.0]])
    # Pass through the goal for HOLD - 1 steps, then leave: not solved.
    for pose in [far] + [goal] * (T.HOLD - 1) + [far] * 5:
        j.update(pose)
    assert not j.solved.item() and j.solved_at.item() == -1
    # Stay HOLD steps: solved, at the step the hold completed.
    for _ in range(T.HOLD):
        j.update(goal)
    assert j.solved.item() and j.solved_at.item() == j.steps
    # Leaving afterwards doesn't undo it.
    j.update(far)
    assert j.solved.item()


def test_judge_tolerances_and_angle_wrap():
    goal = torch.tensor([[256.0, 256.0, 0.05]] * 4)
    near = torch.tensor([
        [256.0 + 15.0, 256.0, 0.05],                    # 15 px off: inside
        [256.0 + 25.0, 256.0, 0.05],                    # 25 px off: outside
        [256.0, 256.0, 0.05 + 2 * math.pi - 0.2],       # same angle minus 0.2 rad, wrapped: inside
        [256.0, 256.0, 0.05 + math.radians(30)],        # 30 degrees off: outside
    ])
    j = T.Judge(goal)
    for _ in range(T.HOLD):
        j.update(near)
    assert j.solved.tolist() == [True, False, True, False]


def test_doing_nothing_solves_nothing():
    tasks = T.sample_tasks(64, seed=3)
    sim = PushTSim(64)
    st = sim.make_state(tasks["start_pusher"], tasks["start_block"])
    j = T.Judge(tasks["goal_block"])
    for _ in range(20):
        st = sim.step(st, torch.zeros(64, 2))
        j.update(st.block_pose)
    assert j.solved.sum().item() == 0
