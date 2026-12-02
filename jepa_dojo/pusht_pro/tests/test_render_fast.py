"""The fused renderer draws the same images as render.Renderer (the one the grader uses)."""
import torch

from jepa_dojo.pusht_pro import tasks as T
from jepa_dojo.pusht_pro.render import Renderer
from jepa_dojo.pusht_pro.render_fast import FastRenderer


def test_fast_renderer_matches_renderer():
    t = T.sample_tasks(48, 7)
    pos = torch.cat([t["start_pusher"], t["goal_pusher"]])
    pose = torch.cat([t["start_block"], t["goal_block"]])
    a = Renderer(224, device="cpu").render(pos, pose).int()
    b = FastRenderer(224, device="cpu").render(pos, pose).int()
    diff = (a - b).abs()
    assert diff.max() <= 1, diff.max()
    assert (diff > 0).float().mean() < 1e-4, (diff > 0).float().mean()


def test_fast_renderer_goal_outline_matches():
    t = T.sample_tasks(8, 3)
    a = Renderer(96, device="cpu").render(t["start_pusher"], t["start_block"], t["goal_block"]).int()
    b = FastRenderer(96, device="cpu").render(t["start_pusher"], t["start_block"], t["goal_block"]).int()
    assert (a - b).abs().max() <= 1
