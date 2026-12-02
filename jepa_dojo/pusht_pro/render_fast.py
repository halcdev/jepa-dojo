"""A fused GPU version of render.Renderer, for training at scale. Same images (see tests/test_render_fast.py).

render.Renderer builds each frame at 512 x 512 with a few dozen whole-image tensor operations, then
shrinks it bilinearly to the model's size. Training renders 512 such frames per step, so that cost
adds up. Here one Warp thread computes one output pixel: it evaluates only the source pixels the
bilinear shrink reads (4 per output pixel), with the same tests, colours and arithmetic as Renderer,
and blends them. Output: uint8 [B, size, size, 3], like Renderer.

The grader keeps using render.Renderer. This file is for methods (training data, imagined frames),
where speed matters and a rare 1-level rounding difference does not.
"""
from __future__ import annotations

import torch
import warp as wp

from .render import LIGHT_GRAY, LIGHT_GREEN, OUTLINE, ROYAL_BLUE, SLATE_GRAY, WALL_RADIUS, WALLS, _fill
from .sim import PUSHER_RADIUS, T_BOXES, WINDOW
from .warp_sim import warp_device

wp.config.quiet = True


@wp.func
def seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float):
    dx = bx - ax
    dy = by - ay
    t = wp.clamp(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    ex = px - (ax + t * dx)
    ey = py - (ay + t * dy)
    return wp.sqrt(ex * ex + ey * ey)


@wp.func
def source_pixel(px: float, py: float, p: wp.vec2, b: wp.vec3, g: wp.vec3, has_goal: int,
                 boxes: wp.array2d(dtype=float), walls: wp.array2d(dtype=float), pal: wp.array2d(dtype=float)):
    """Colour of 512-px pixel (px, py), painted in Renderer's order: walls, goal, pusher, block."""
    col = wp.vec3(255.0, 255.0, 255.0)
    for k in range(4):
        if seg_dist(px, py, walls[k, 0], walls[k, 1], walls[k, 2], walls[k, 3]) <= WALL_RADIUS_W:
            col = wp.vec3(pal[0, 0], pal[0, 1], pal[0, 2])
    if has_goal == 1:
        c = wp.cos(g[2])
        s = wp.sin(g[2])
        dx = px - g[0]
        dy = py - g[1]
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        for k in range(boxes.shape[0]):
            ox = wp.abs(lx - boxes[k, 0]) - boxes[k, 2]
            oy = wp.abs(ly - boxes[k, 1]) - boxes[k, 3]
            if ox <= 0.0 and oy <= 0.0:
                col = wp.vec3(pal[5, 0], pal[5, 1], pal[5, 2])
    dxp = px - p[0]
    dyp = py - p[1]
    d = wp.sqrt(dxp * dxp + dyp * dyp)
    if d <= PUSHER_R_W:
        col = wp.vec3(pal[1, 0], pal[1, 1], pal[1, 2])
        if d > PUSHER_R_W - OUTLINE_W:
            col = wp.vec3(pal[2, 0], pal[2, 1], pal[2, 2])
    c = wp.cos(b[2])
    s = wp.sin(b[2])
    dx = px - b[0]
    dy = py - b[1]
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    inside = int(0)
    edge = int(0)
    for k in range(boxes.shape[0]):
        ox = wp.abs(lx - boxes[k, 0]) - boxes[k, 2]
        oy = wp.abs(ly - boxes[k, 1]) - boxes[k, 3]
        if ox <= 0.0 and oy <= 0.0:
            inside = 1
            if wp.max(ox, oy) > -OUTLINE_W:
                edge = 1
    if inside == 1:
        col = wp.vec3(pal[3, 0], pal[3, 1], pal[3, 2])
        if edge == 1:
            col = wp.vec3(pal[4, 0], pal[4, 1], pal[4, 2])
    return col


WALL_RADIUS_W = wp.constant(float(WALL_RADIUS))
PUSHER_R_W = wp.constant(float(PUSHER_RADIUS))
OUTLINE_W = wp.constant(float(OUTLINE))
SRC = int(WINDOW)


@wp.kernel
def render_kernel(pusher: wp.array(dtype=wp.vec2), block: wp.array(dtype=wp.vec3), goal: wp.array(dtype=wp.vec3),
                  has_goal: int, size: int, scale: float, boxes: wp.array2d(dtype=float),
                  walls: wp.array2d(dtype=float), pal: wp.array2d(dtype=float), out: wp.array4d(dtype=wp.uint8)):
    i, yy, xx = wp.tid()
    # Bilinear shrink with align_corners=False, as F.interpolate does: source = (dst + 0.5) * scale - 0.5,
    # clamped at 0; neighbours x0 and min(x0 + 1, 511).
    sx = wp.max((float(xx) + 0.5) * scale - 0.5, 0.0)
    sy = wp.max((float(yy) + 0.5) * scale - 0.5, 0.0)
    x0 = int(sx)
    y0 = int(sy)
    x1 = wp.min(x0 + 1, 511)
    y1 = wp.min(y0 + 1, 511)
    lx = sx - float(x0)
    ly = sy - float(y0)
    p = pusher[i]
    b = block[i]
    g = goal[i]
    c00 = source_pixel(float(x0), float(y0), p, b, g, has_goal, boxes, walls, pal)
    c01 = source_pixel(float(x1), float(y0), p, b, g, has_goal, boxes, walls, pal)
    c10 = source_pixel(float(x0), float(y1), p, b, g, has_goal, boxes, walls, pal)
    c11 = source_pixel(float(x1), float(y1), p, b, g, has_goal, boxes, walls, pal)
    top = c00 * (1.0 - lx) + c01 * lx
    bot = c10 * (1.0 - lx) + c11 * lx
    v = top * (1.0 - ly) + bot * ly
    for ch in range(3):
        out[i, yy, xx, ch] = wp.uint8(int(wp.clamp(wp.rint(v[ch]), 0.0, 255.0)))


class FastRenderer:
    """Drop-in for render.Renderer(size).render(...) on a GPU (or CPU, slowly)."""

    def __init__(self, size=224, device="cuda"):
        self.size, self.device = size, device
        self.wdev = warp_device(device)
        self.boxes = wp.array(torch.tensor(T_BOXES, dtype=torch.float32).numpy(), device=self.wdev)
        self.walls = wp.array(torch.tensor(WALLS, dtype=torch.float32).numpy(), device=self.wdev)
        pal = [LIGHT_GRAY, _fill(ROYAL_BLUE), ROYAL_BLUE, _fill(SLATE_GRAY), SLATE_GRAY, LIGHT_GREEN]
        self.pal = wp.array(torch.tensor(pal, dtype=torch.float32).numpy(), device=self.wdev)

    def render(self, pusher_pos, block_pose, goal_pose=None):
        B = pusher_pos.shape[0]
        dev = torch.device(self.device)
        p = pusher_pos.to(dev, torch.float32).contiguous()
        b = block_pose.to(dev, torch.float32).contiguous()
        g = (goal_pose if goal_pose is not None else block_pose).to(dev, torch.float32).contiguous()
        out = torch.empty(B, self.size, self.size, 3, dtype=torch.uint8, device=dev)
        if B == 0:
            return out
        wp.launch(render_kernel, dim=(B, self.size, self.size), device=self.wdev, inputs=[
            wp.from_torch(p, dtype=wp.vec2), wp.from_torch(b, dtype=wp.vec3), wp.from_torch(g, dtype=wp.vec3),
            int(goal_pose is not None), self.size, float(SRC) / self.size, self.boxes, self.walls, self.pal,
            wp.from_torch(out)])
        return out
