"""The true-physics planner solves easy tasks. Run: python -m pytest jepa_dojo/pusht_pro/tests -q"""
import torch

from jepa_dojo.pusht_pro import expert as E


def test_expert_solves_an_easy_push_and_turn():
    tasks = {"start_pusher": torch.tensor([[150.0, 256.0], [256.0, 420.0]]),
             "start_block": torch.tensor([[256.0, 256.0, 0.0], [256.0, 230.0, 0.0]]),
             "goal_block": torch.tensor([[310.0, 256.0, 0.0], [256.0, 230.0, 0.8]]),   # 54 px push; 46 deg turn
             "goal_pusher": torch.zeros(2, 2)}
    cfg = E.PlannerConfig(samples=128, horizon=8, iters=3, elites=12)
    r = E.solve(tasks, cfg, "cpu", time_limit=120)
    assert r["solved"].all(), r["solved_at"]
    # The recorded episode replays exactly in the simulator: actions and states agree.
    from jepa_dojo.pusht_pro.warp_sim import WarpPushT
    sim = WarpPushT(2, device="cpu")
    p, v, q = r["pusher_pos"][:, 0], r["pusher_vel"][:, 0], r["block_pose"][:, 0]
    for t in range(r["action"].shape[1]):
        p, v, q = sim.step(p, v, q, r["action"][:, t])
    assert torch.allclose(q, r["block_pose"][:, -1], atol=1e-3)
