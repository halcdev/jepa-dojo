"""Batched Push-T renderer in PyTorch, matching the original's look.

The original draws with pygame at 512 x 512 (fill = colour x 1.2, an outline in the base colour)
and shrinks the image bilinearly to the model's resolution. This does the same on tensors, in chunks
so GPU memory stays small. Output: uint8 [B, size, size, 3].
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .sim import PUSHER_RADIUS, T_BOXES, WINDOW

WHITE = (255, 255, 255)
LIGHT_GRAY = (211, 211, 211)        # walls
ROYAL_BLUE = (65, 105, 225)         # pusher
SLATE_GRAY = (119, 136, 153)        # block
LIGHT_GREEN = (144, 238, 144)       # goal outline (off by default in the benchmark)
WALLS = ((5.0, 506.0, 5.0, 5.0), (5.0, 5.0, 506.0, 5.0), (506.0, 5.0, 506.0, 506.0), (5.0, 506.0, 506.0, 506.0))
WALL_RADIUS = 2.0
OUTLINE = 2.0                       # outline width in 512-px pixels


def _fill(color):
    return tuple(min(255.0, 1.2 * c) for c in color)


class Renderer:
    def __init__(self, size=224, device="cpu", chunk=64):
        self.size, self.device, self.chunk = size, device, chunk
        n = int(WINDOW)
        coords = torch.arange(n, device=device, dtype=torch.float32)          # pygame pixel coordinates
        self.ys, self.xs = torch.meshgrid(coords, coords, indexing="ij")    # [512,512]
        self.boxes = torch.tensor(T_BOXES, device=device)
        self.walls = self._walls_layer()

    def _walls_layer(self):
        img = torch.ones(3, int(WINDOW), int(WINDOW), device=self.device) * 255
        for ax, ay, bx, by in WALLS:
            d = self._seg_dist(ax, ay, bx, by)
            img = torch.where((d <= WALL_RADIUS)[None], torch.tensor(LIGHT_GRAY, device=self.device,
                                                                     dtype=torch.float32)[:, None, None], img)
        return img

    def _seg_dist(self, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        t = (((self.xs - ax) * dx + (self.ys - ay) * dy) / (dx * dx + dy * dy)).clamp(0, 1)
        return torch.hypot(self.xs - (ax + t * dx), self.ys - (ay + t * dy))

    @staticmethod
    def _paint(img, inside, edge, color):
        """img [b,3,H,W]; inside/edge [b,H,W] masks. Fill inside, outline on its 1 px edge."""
        fill = torch.tensor(_fill(color), device=img.device)[None, :, None, None]
        line = torch.tensor(color, device=img.device, dtype=torch.float32)[None, :, None, None]
        inside = inside[:, None]
        img = torch.where(inside, fill, img)
        return torch.where(inside & edge[:, None], line, img)

    def _t_masks(self, pose):
        """Inside mask and outline mask of the T for poses [b,3], at 512 x 512."""
        x, y, a = pose[:, 0, None, None], pose[:, 1, None, None], pose[:, 2, None, None]
        c, s = torch.cos(a), torch.sin(a)
        dx, dy = self.xs[None] - x, self.ys[None] - y
        lx, ly = dx * c + dy * s, -dx * s + dy * c
        inside = torch.zeros_like(lx, dtype=torch.bool)
        edge = torch.zeros_like(inside)
        for bx, by, hw, hh in self.boxes.tolist():
            ox, oy = (lx - bx).abs() - hw, (ly - by).abs() - hh
            box_in = (ox <= 0) & (oy <= 0)
            inside |= box_in
            edge |= box_in & (torch.maximum(ox, oy) > -OUTLINE)
        return inside, edge

    def render(self, pusher_pos, block_pose, goal_pose=None):
        """pusher_pos [B,2], block_pose [B,3], optional goal_pose [B,3] drawn as the green T."""
        out = []
        B = pusher_pos.shape[0]
        for i in range(0, B, self.chunk):
            p, b = pusher_pos[i:i + self.chunk].float(), block_pose[i:i + self.chunk].float()
            img = self.walls[None].expand(p.shape[0], -1, -1, -1).clone()
            if goal_pose is not None:
                g_in, _ = self._t_masks(goal_pose[i:i + self.chunk].float())
                color = torch.tensor(LIGHT_GREEN, device=img.device, dtype=torch.float32)[None, :, None, None]
                img = torch.where(g_in[:, None], color, img)
            d = torch.hypot(self.xs[None] - p[:, 0, None, None], self.ys[None] - p[:, 1, None, None])
            img = self._paint(img, d <= PUSHER_RADIUS, d > PUSHER_RADIUS - OUTLINE, ROYAL_BLUE)
            t_in, t_edge = self._t_masks(b)
            img = self._paint(img, t_in, t_edge, SLATE_GRAY)
            img = F.interpolate(img, size=(self.size, self.size), mode="bilinear", align_corners=False)
            out.append(img.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1))
        return torch.cat(out, 0)
