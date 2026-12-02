"""Physics checks for the Push-T simulator. Run: python -m pytest jepa_dojo/pusht_pro/tests -q"""
import math

import torch

from jepa_dojo.pusht_pro import sim as S
from jepa_dojo.pusht_pro.sim import PushTSim


def gaps(sim, st):
    """Smallest pusher-block gap and smallest corner-wall gap (negative = overlap), per env."""
    g1, _, _ = sim._pusher_box_contacts(st.pusher_pos, st.block_pose)
    g2, _, _ = sim._wall_contacts(st.block_pose)
    return g1.min(1).values, g2.min(1).values


def run(sim, st, target, steps):
    """Drive the pusher toward absolute targets with relative actions, record the worst overlaps."""
    worst_pb, worst_wall = torch.full((st.pusher_pos.shape[0],), 1e9), torch.full((st.pusher_pos.shape[0],), 1e9)
    for _ in range(steps):
        a = ((target - st.pusher_pos) / S.ACTION_SCALE).clamp(-1, 1)
        st = sim.step(st, a)
        pb, wall = gaps(sim, st)
        worst_pb, worst_wall = torch.minimum(worst_pb, pb), torch.minimum(worst_wall, wall)
    return st, worst_pb, worst_wall


def test_mass_properties():
    # Area-weighted centre: bar 3600 px^2 at y=15, stem 2700 px^2 at y=75.
    assert abs(S.COM_LOCAL[1] - (3600 * 15 + 2700 * 75) / 6300) < 1e-9
    assert S.INERTIA > 0


def test_untouched_block_stays_still():
    sim = PushTSim(1)
    st = sim.make_state([[60.0, 60.0]], [[256.0, 256.0, 0.3]])
    st, _, _ = run(sim, st, torch.tensor([[70.0, 60.0]]), 20)
    assert torch.allclose(st.block_pose, torch.tensor([[256.0, 256.0, 0.3]]), atol=1e-4)


def test_push_through_centre_of_mass_translates_without_turning():
    sim = PushTSim(1)
    # The stem's bottom face is at y = 256 + 120, centred on x = 256, which is on the line through the
    # centre of mass. Push straight up into it.
    st = sim.make_state([[256.0, 430.0]], [[256.0, 256.0, 0.0]])
    st, worst, _ = run(sim, st, torch.tensor([[256.0, 250.0]]), 15)
    assert st.block_pose[0, 1] < 200, st.block_pose
    assert abs(st.block_pose[0, 2].item()) < 0.01
    assert abs(st.block_pose[0, 0].item() - 256.0) < 0.5
    assert worst.item() > -1.0, f"pusher sank {-worst.item():.2f} px into the block"


def test_off_centre_push_turns_the_block():
    sim = PushTSim(1)
    st = sim.make_state([[256.0 + 50.0, 200.0]], [[256.0, 256.0, 0.0]])  # push the bar's end downward
    st, _, _ = run(sim, st, torch.tensor([[306.0, 330.0]]), 15)
    assert abs(st.block_pose[0, 2].item()) > 0.2


def test_fast_pusher_never_tunnels():
    sim = PushTSim(64)
    torch.manual_seed(0)
    angles = torch.rand(64) * 2 * math.pi
    pose = torch.stack([torch.full((64,), 256.0), torch.full((64,), 256.0), angles], 1)
    start = torch.stack([torch.full((64,), 40.0), 100 + torch.rand(64) * 300], 1)
    st = sim.make_state(start, pose)
    st, worst, worst_wall = run(sim, st, torch.tensor([[470.0, 256.0]]).expand(64, 2), 30)
    assert worst.min().item() > -1.5, f"worst overlap {-worst.min().item():.2f} px"
    assert worst_wall.min().item() > -1.5


def test_pinned_block_stops_the_pusher():
    sim = PushTSim(1)
    st = sim.make_state([[300.0, 120.0]], [[440.0, 100.0, 0.0]])   # bar's right end near the right wall
    st, worst, worst_wall = run(sim, st, torch.tensor([[505.0, 120.0]]), 40)
    assert worst_wall.item() > -1.5, f"block went {-worst_wall.item():.2f} px into the wall"
    assert worst.item() > -1.5, f"pusher went {-worst.item():.2f} px into the pinned block"


def test_pusher_stays_on_the_table():
    sim = PushTSim(1)
    st = sim.make_state([[50.0, 50.0]], [[256.0, 400.0, 0.0]])
    st, _, _ = run(sim, st, torch.tensor([[-500.0, -500.0]]), 30)
    assert (st.pusher_pos >= S.WALL_LO + S.PUSHER_RADIUS - 1e-3).all()


def test_friction_drags_the_block_sideways():
    """Pushing the bar's flat face at an angle: with friction the block follows the pusher's sideways motion."""
    out = {}
    for mu in (0.0, 0.3):
        sim = PushTSim(1, mu=mu)
        st = sim.make_state([[256.0 + S.COM_LOCAL[0], 256.0 - 40.0]], [[256.0, 256.0, 0.0]])
        target = torch.tensor([[256.0 + 60.0, 256.0 + 60.0]])           # down and to the right
        st, _, _ = run(sim, st, target, 8)
        out[mu] = st.block_pose[0, 0].item() - 256.0
    assert out[0.3] > out[0.0] + 1.0, out


def test_batch_matches_single():
    torch.manual_seed(1)
    pose = torch.tensor([[256.0, 256.0, 0.7], [200.0, 300.0, -1.0], [300.0, 220.0, 2.0]])
    pos = torch.tensor([[150.0, 150.0], [120.0, 380.0], [420.0, 200.0]])
    actions = torch.rand(10, 3, 2) * 2 - 1
    batch = PushTSim(3)
    st = batch.make_state(pos, pose)
    for a in actions:
        st = batch.step(st, a)
    for i in range(3):
        one = PushTSim(1)
        s1 = one.make_state(pos[i:i + 1], pose[i:i + 1])
        for a in actions:
            s1 = one.step(s1, a[i:i + 1])
        assert torch.allclose(s1.block_pose, st.block_pose[i:i + 1], atol=1e-3)
