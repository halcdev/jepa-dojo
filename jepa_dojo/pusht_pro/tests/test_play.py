"""Checks for the play data. Run: python -m pytest jepa_dojo/pusht_pro/tests -q"""
import torch

from jepa_dojo.pusht_pro import play
from jepa_dojo.pusht_pro import sim as S


def test_play_is_repeatable_and_valid():
    a = play.generate(32, seed=0, length=60)
    b = play.generate(32, seed=0, length=60)
    assert all(torch.equal(a["arrays"][k], b["arrays"][k]) for k in a["arrays"])
    arr = a["arrays"]
    assert arr["action"].abs().max() <= 1.0
    assert arr["pusher_pos"].shape == (32, 61, 2) and arr["action"].shape == (32, 60, 2)
    c = S.PushTSim(1).world_corners(arr["block_pose"].reshape(-1, 3))
    assert (c >= S.WALL_LO - 1.0).all() and (c <= S.WALL_HI + 1.0).all(), "block left the table"


def test_explorer_actually_plays_with_the_block():
    # Measured on 256 episodes x 200 steps: contact 59%, every episode moves the block, 442/512 cells.
    st = play.stats(play.generate(128, seed=1)["arrays"])
    assert st["contact"] > 0.4
    assert st["moved_block"] > 0.95
    assert st["block_path_px_median"] > 200
    assert st["pose_cells_of_512"] > 350
