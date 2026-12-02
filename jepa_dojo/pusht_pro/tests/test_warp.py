"""The Warp kernel must be the same physics as the reference sim.py."""
import math

import torch

from jepa_dojo.pusht_pro.sim import PushTSim
from jepa_dojo.pusht_pro.warp_sim import WarpPushT


def _random_rollout(device, B=64, steps=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    angles = torch.rand(B, generator=g) * 2 * math.pi
    pose = torch.stack([150 + torch.rand(B, generator=g) * 212, 150 + torch.rand(B, generator=g) * 212, angles], 1)
    pos = torch.rand(B, 2, generator=g) * 400 + 56
    # Actions that head for the block half the time, so there is plenty of contact.
    return pos, pose, g


def test_warp_matches_reference():
    B, steps = 64, 30
    pos, pose, g = _random_rollout("cpu", B, steps)
    ref = PushTSim(B)
    st = ref.make_state(pos, pose)
    fast = WarpPushT(B, device="cpu")
    p, v, q = pos.clone(), torch.zeros_like(pos), pose.clone()
    worst = 0.0
    for t in range(steps):
        toward = ((st.block_pose[:, :2] - st.pusher_pos) / 100).clamp(-1, 1)
        noise = torch.rand(B, 2, generator=g) * 2 - 1
        a = torch.where((torch.arange(B) % 2 == 0)[:, None], toward, noise)
        st = ref.step(st, a)
        p, v, q = fast.step(p, v, q, a)
        worst = max(worst, (q - st.block_pose).abs().max().item(), (p - st.pusher_pos).abs().max().item())
        # Re-sync each step so the comparison tests one step of physics, not chaos over 30 steps.
        p, v, q = st.pusher_pos.clone(), st.pusher_vel.clone(), st.block_pose.clone()
    assert worst < 1e-2, f"Warp and reference differ by {worst}"


def _mixed_actions(st_pos, st_pose, g, t):
    """Pushes toward the block, noise, and pushes pinning the block into a wall, by env."""
    B = st_pos.shape[0]
    toward = ((st_pose[:, :2] - st_pos) / 100).clamp(-1, 1)
    noise = torch.rand(B, 2, generator=g) * 2 - 1
    wall = torch.tensor([[-1.0, -0.6]]).expand(B, 2)
    k = torch.arange(B) % 3
    return torch.where((k == 0)[:, None], toward, torch.where((k == 1)[:, None], noise, wall if t > 15 else toward))


def test_dense_kernel_matches_reference():
    """The original kernel (kept for comparison and rollback) is the same physics too."""
    B, steps = 48, 20
    pos, pose, g = _random_rollout("cpu", B, steps, seed=1)
    ref, fast = PushTSim(B), WarpPushT(B, device="cpu", kernel="dense")
    st = ref.make_state(pos, pose)
    worst = 0.0
    for t in range(steps):
        a = _mixed_actions(st.pusher_pos, st.block_pose, g, t)
        p, v, q = fast.step(st.pusher_pos, st.pusher_vel, st.block_pose, a)
        st = ref.step(st, a)
        worst = max(worst, (q - st.block_pose).abs().max().item(), (p - st.pusher_pos).abs().max().item())
    assert worst < 1e-2, worst


def test_active_kernel_equals_dense_bit_for_bit():
    """Skipping inactive contacts changes no arithmetic: free-running on the CPU, the two kernels give identical
    states (on a GPU they differ in the last bits: the compiler fuses multiply-adds differently),
    including blocks pinned against walls and corners (env 2, 5, ...) and blocks starting in a table corner."""
    B, steps = 96, 60
    pos, pose, g = _random_rollout("cpu", B, steps, seed=2)
    pose[:8, :2] = torch.tensor([60.0, 40.0])                   # T near the top-left corner
    a_sim, d_sim = WarpPushT(B, device="cpu", kernel="active"), WarpPushT(B, device="cpu", kernel="dense")
    pa, va, qa = pos.clone(), torch.zeros_like(pos), pose.clone()
    pd, vd, qd = pos.clone(), torch.zeros_like(pos), pose.clone()
    walls = 0
    for t in range(steps):
        a = _mixed_actions(pd, qd, g, t)
        pa, va, qa = a_sim.step(pa, va, qa, a)
        pd, vd, qd = d_sim.step(pd, vd, qd, a)
        assert torch.equal(pa, pd) and torch.equal(va, vd) and torch.equal(qa, qd), t
        walls += int((PushTSim(1)._wall_contacts(qd)[0].min(1).values < 2.0).sum())
    assert walls > 50, walls                                    # the wall solver was exercised


def test_rollout_equals_steps_and_planner_cost():
    """rollout() runs the same physics as step() (bit for bit) and computes TrueSimPlanner's cost."""
    from jepa_dojo.pusht_pro import expert as E
    from jepa_dojo.pusht_pro import tasks as T
    n, N, H, rep = 3, 8, 4, 3
    tk = T.sample_tasks(n, seed=4)
    pos, pose, goal = tk["start_pusher"], tk["start_block"], tk["goal_block"]
    vel = torch.zeros_like(pos)
    g = torch.Generator().manual_seed(0)
    toward = ((pose[:, :2] - pos) / 100).clamp(-1, 1)
    seqs = (toward[:, None, None] + 0.5 * torch.randn(n, N, H, 2, generator=g)).clamp(-1, 1)
    sim = WarpPushT(n * N, device="cpu")
    cost, pf, vf, qf = sim.rollout(pos, vel, pose, seqs.reshape(n * N, H, 2), repeat=rep, goal=goal,
                                   in_pos=T.POS_TOL * 0.8, in_angle=T.ANGLE_TOL * 0.8, final=True)
    p, v, q = (x.repeat_interleave(N, 0) for x in (pos, vel, pose))
    flat = seqs.reshape(n * N, H, 2)
    for h in range(H):
        for _ in range(rep):
            p, v, q = sim.step(p, v, q, flat[:, h])
    assert torch.equal(pf, p) and torch.equal(vf, v) and torch.equal(qf, q)
    cfg = E.PlannerConfig(samples=N, horizon=H, repeat=rep)
    planner = E.TrueSimPlanner(n, cfg, device="cpu")
    want = planner.rollout_cost(pos, vel, pose, goal, seqs)
    fused = E.TrueSimPlanner(n, cfg, device="cpu", fused=True).rollout_cost(pos, vel, pose, goal, seqs)
    assert torch.allclose(cost.reshape(n, N), want, rtol=1e-5, atol=1e-3), (cost.reshape(n, N) - want).abs().max()
    assert torch.equal(fused, cost.reshape(n, N))


def test_kernel_choice(monkeypatch):
    import pytest
    assert WarpPushT(2, device="cpu").kernel == "active"
    monkeypatch.setenv("JEPA_DOJO_PUSHT_PRO_KERNEL", "dense")
    assert WarpPushT(2, device="cpu").kernel == "dense"
    assert WarpPushT(2, device="cpu", kernel="active").kernel == "active"
    with pytest.raises(ValueError):
        WarpPushT(2, device="cpu", kernel="sparse")
    with pytest.raises(ValueError):
        WarpPushT(2, device="cpu", kernel="dense").rollout(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 3),
                                                           torch.zeros(2, 1, 2))


def test_rollout_one_sequence_leaves_placeholders_alone():
    """With one sequence and final=False the kernel must not write final states into the shared placeholders."""
    sim = WarpPushT(1, device="cpu")
    before = [t.clone() for t in sim._none]
    sim.rollout(torch.tensor([[200.0, 200.0]]), torch.zeros(1, 2), torch.tensor([[256.0, 256.0, 0.3]]),
                torch.full((1, 2, 2), 0.5), goal=torch.tensor([[300.0, 300.0, 0.0]]))
    assert all(torch.equal(a, b) for a, b in zip(before, sim._none))
