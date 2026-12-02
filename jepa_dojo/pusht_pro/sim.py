"""Batched Push-T physics in PyTorch (CPU or GPU).

Same task as the standard Push-T (512 px table with walls, a 15 px round pusher steered by a PD
controller toward each commanded point, a 120 x 120 px T-shaped block), with cleaner physics:

- Quasi-static pushing, as in the original (pymunk `damping = 0`): the block only moves while it is
  pushed and stops when contact ends, like a heavy block on a high-friction table.
- Contacts are solved with sequential impulses and speculative contacts, so nothing tunnels or
  sinks. Pusher-block and block-wall contacts have Coulomb friction (`mu`, default 0.3). The
  original had no contact friction because its friction was set on bodies, where pymunk ignores it.
- The block's centre of mass and moment of inertia are computed correctly (the original averaged
  the two bars' centres and counted one bar's inertia twice).
- Walls stop the pusher too (the original's pusher could leave the table).

State per environment (all float32 tensors of shape [B, ...]):
  pusher_pos [B,2], pusher_vel [B,2], block_pose [B,3] = (x, y, angle) of the block's frame origin,
  matching the original's `block.position` and `block.angle`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# Geometry and control, as in the original Push-T.
WINDOW = 512.0
WALL_LO, WALL_HI = 5.0 + 2.0, 506.0 - 2.0      # inner faces of the walls (segment +- radius 2)
PUSHER_RADIUS = 15.0                            # 0.375 * scale 40
DT = 0.01                                       # physics step (s)
CONTROL_HZ = 10
SUBSTEPS = int(round(1.0 / (DT * CONTROL_HZ)))  # 10 physics steps per action
K_P, K_V = 100.0, 20.0
ACTION_SCALE = 100.0                            # relative actions in [-1, 1] move the target by up to 100 px

# The T, in the block's local frame (scale 30): a 120 x 30 bar and a 30 x 90 stem below it.
# Each box is (center_x, center_y, half_width, half_height).
T_BOXES = ((0.0, 15.0, 60.0, 15.0), (0.0, 75.0, 15.0, 45.0))


def _t_mass_properties():
    areas = [4 * hw * hh for _, _, hw, hh in T_BOXES]
    total = sum(areas)
    cx = sum(a * b[0] for a, b in zip(areas, T_BOXES)) / total
    cy = sum(a * b[1] for a, b in zip(areas, T_BOXES)) / total
    mass = 1.0
    inertia = 0.0
    for a, (bx, by, hw, hh) in zip(areas, T_BOXES):
        m = mass * a / total
        inertia += m * ((2 * hw) ** 2 + (2 * hh) ** 2) / 12.0 + m * ((bx - cx) ** 2 + (by - cy) ** 2)
    return (cx, cy), mass, inertia


COM_LOCAL, MASS, INERTIA = _t_mass_properties()


def _rot(angle):
    c, s = torch.cos(angle), torch.sin(angle)
    return c, s


def _cross(a, b):
    """2D cross product of [...,2] tensors."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass
class PushTState:
    pusher_pos: torch.Tensor
    pusher_vel: torch.Tensor
    block_pose: torch.Tensor

    def clone(self):
        return PushTState(self.pusher_pos.clone(), self.pusher_vel.clone(), self.block_pose.clone())


class PushTSim:
    """B Push-T environments stepped together.

    sim = PushTSim(batch=1024, device="cuda")
    state = sim.make_state(pusher_pos, block_pose)
    state = sim.step(state, actions)      # actions [B,2]: relative in [-1,1], or absolute targets if relative=False
    """

    def __init__(self, batch, device="cpu", mu=0.3, iterations=8, relative=True, dtype=torch.float32):
        self.batch, self.device, self.mu, self.iterations, self.relative = batch, device, mu, iterations, relative
        self.dtype = dtype
        t = lambda x: torch.tensor(x, device=device, dtype=dtype)
        self.boxes = t(T_BOXES)                      # [2,4]
        self.com_local = t(COM_LOCAL)                # [2]
        # The 8 corners of the two boxes, local frame: [8,2]
        corners = []
        for bx, by, hw, hh in T_BOXES:
            corners += [(bx - hw, by - hh), (bx + hw, by - hh), (bx + hw, by + hh), (bx - hw, by + hh)]
        self.corners = t(corners)
        # Wall normals pointing into the table, and the coordinate each wall bounds.
        self.wall_normals = t([(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)])  # [4,2]

    def make_state(self, pusher_pos, block_pose):
        pusher_pos = torch.as_tensor(pusher_pos, device=self.device, dtype=self.dtype).reshape(-1, 2)
        block_pose = torch.as_tensor(block_pose, device=self.device, dtype=self.dtype).reshape(-1, 3)
        return PushTState(pusher_pos.clone(), torch.zeros_like(pusher_pos), block_pose.clone())

    # ---------------------------------------------------------------- geometry helpers

    def world_corners(self, block_pose):
        """[B,8,2] corners of the T in world coordinates."""
        c, s = _rot(block_pose[:, 2])
        x = self.corners[None, :, 0] * c[:, None] - self.corners[None, :, 1] * s[:, None]
        y = self.corners[None, :, 0] * s[:, None] + self.corners[None, :, 1] * c[:, None]
        return torch.stack([x + block_pose[:, :1], y + block_pose[:, 1:2]], -1)

    def com_world(self, block_pose):
        c, s = _rot(block_pose[:, 2])
        lx, ly = self.com_local[0], self.com_local[1]
        return torch.stack([block_pose[:, 0] + lx * c - ly * s, block_pose[:, 1] + lx * s + ly * c], -1)

    def _pusher_box_contacts(self, pusher_pos, block_pose):
        """Closest-feature contact between the pusher and each of the T's two boxes.

        Returns per box: signed gap [B,2] (negative = overlapping), contact point on the box in world
        coordinates [B,2,2], and the normal pointing from the pusher into the block [B,2,2].
        """
        c, s = _rot(block_pose[:, 2])
        d = pusher_pos - block_pose[:, :2]                                # [B,2]
        lx = d[:, 0] * c + d[:, 1] * s                                   # pusher centre in block frame
        ly = -d[:, 0] * s + d[:, 1] * c
        bx, by, hw, hh = (self.boxes[:, i] for i in range(4))             # each [2]
        qx, qy = lx[:, None] - bx[None], ly[:, None] - by[None]           # [B,2] relative to box centres
        ox, oy = qx.abs() - hw[None], qy.abs() - hh[None]                 # outside distances per axis
        outside = (ox > 0) | (oy > 0)
        # Closest point on the box boundary (local, relative to the box centre).
        cx_out, cy_out = qx.clamp(-hw, hw), qy.clamp(-hh, hh)
        push_x = ox > oy                                                  # inside: exit through the nearer face
        cx_in = torch.where(push_x, torch.sign(qx) * hw, qx)
        cy_in = torch.where(push_x, qy, torch.sign(qy) * hh)
        px = torch.where(outside, cx_out, cx_in)
        py = torch.where(outside, cy_out, cy_in)
        vx, vy = qx - px, qy - py                                         # from surface point to pusher centre
        dist = torch.sqrt(vx * vx + vy * vy + 1e-12)
        nx_out, ny_out = vx / dist, vy / dist
        nx_in = torch.where(push_x, torch.sign(qx), torch.zeros_like(qx))
        ny_in = torch.where(push_x, torch.zeros_like(qy), torch.sign(qy))
        nx = torch.where(outside, nx_out, nx_in)                          # box -> pusher, local frame
        ny = torch.where(outside, ny_out, ny_in)
        sd = torch.where(outside, dist, -torch.minimum(-ox, -oy))         # signed distance of centre to box
        gap = sd - PUSHER_RADIUS
        # Back to world frame. Contact point on the box surface; normal flipped to point into the block.
        wpx = (px + bx[None]) * c[:, None] - (py + by[None]) * s[:, None] + block_pose[:, :1]
        wpy = (px + bx[None]) * s[:, None] + (py + by[None]) * c[:, None] + block_pose[:, 1:2]
        wnx = -(nx * c[:, None] - ny * s[:, None])
        wny = -(nx * s[:, None] + ny * c[:, None])
        return gap, torch.stack([wpx, wpy], -1), torch.stack([wnx, wny], -1)

    def _wall_contacts(self, block_pose):
        """Each corner against each wall: gap [B,32], point [B,32,2], normal into the table [B,32,2]."""
        w = self.world_corners(block_pose)                                # [B,8,2]
        gaps = torch.stack([w[..., 0] - WALL_LO, WALL_HI - w[..., 0], w[..., 1] - WALL_LO, WALL_HI - w[..., 1]], -1)
        B = w.shape[0]
        points = w[:, :, None, :].expand(B, 8, 4, 2).reshape(B, 32, 2)
        normals = self.wall_normals[None, None].expand(B, 8, 4, 2).reshape(B, 32, 2)
        return gaps.reshape(B, 32), points, normals

    # ---------------------------------------------------------------- stepping

    def step(self, state, actions):
        """Advance every environment by one action (SUBSTEPS physics steps). Returns a new state."""
        actions = torch.as_tensor(actions, device=self.device, dtype=self.dtype).reshape(-1, 2)
        target = state.pusher_pos + actions * ACTION_SCALE if self.relative else actions
        st = state.clone()
        for _ in range(SUBSTEPS):
            st = self._substep(st, target)
        return st

    def _substep(self, st, target):
        p, u, pose = st.pusher_pos, st.pusher_vel, st.block_pose
        # PD control of the pusher's velocity, as in the original.
        u = u + (K_P * (target - p) - K_V * u) * DT
        # Walls stop the pusher: limit its velocity so it can't cross a wall this step.
        lo, hi = WALL_LO + PUSHER_RADIUS, WALL_HI - PUSHER_RADIUS
        u = torch.maximum(torch.minimum(u, (hi - p) / DT), (lo - p) / DT)

        # Contacts: 2 pusher-block (other body moves with u) and 32 corner-wall (other body static).
        g1, c1, n1 = self._pusher_box_contacts(p, pose)
        g2, c2, n2 = self._wall_contacts(pose)
        gap = torch.cat([g1, g2], 1)                                      # [B,K]
        point = torch.cat([c1, c2], 1)                                    # [B,K,2]
        normal = torch.cat([n1, n2], 1)                                   # [B,K,2], direction the block is pushed
        other_vel = torch.cat([u[:, None].expand(-1, 2, -1), torch.zeros_like(c2)], 1)
        margin = 2.0 + torch.linalg.norm(u, dim=-1, keepdim=True) * DT
        active = gap < margin                                             # speculative contacts
        com = self.com_world(pose)
        r = point - com[:, None]                                          # lever arm from the centre of mass
        tangent = torch.stack([-normal[..., 1], normal[..., 0]], -1)
        rn, rt = _cross(r, normal), _cross(r, tangent)
        k_n = 1.0 / MASS + rn * rn / INERTIA
        k_t = 1.0 / MASS + rt * rt / INERTIA
        # Velocity the block needs along the normal: close a gap no faster than it closes this step,
        # push out of an overlap gently (Baumgarte).
        bias = torch.where(gap > 0, -gap / DT, -0.2 * gap / DT)
        lam_n = torch.zeros_like(gap)
        lam_t = torch.zeros_like(gap)
        v = torch.zeros_like(p)                                           # quasi-static: block starts at rest
        w = torch.zeros_like(p[:, 0])
        groups = (slice(0, 2), slice(2, None))                            # pusher contacts, then wall contacts
        # Pusher and walls in turn, then walls alone so they always win: a block squeezed against a
        # wall doesn't move into it, and the pusher is stopped below instead.
        schedule = [groups] * self.iterations + [(groups[1],)] * self.iterations
        for passes in schedule:
            for g in passes:
                act = active[:, g]
                # Several corners touching walls at once share the correction (averaged update).
                share = 1.0 / act.sum(1, keepdim=True).clamp(min=1)
                vp = self._point_vel(v, w, r[:, g])
                vn = ((vp - other_vel[:, g]) * normal[:, g]).sum(-1)
                d_n = torch.where(act, (bias[:, g] - vn) / k_n[:, g], torch.zeros_like(vn)) * share
                new_n = torch.clamp(lam_n[:, g] + d_n, min=0.0)
                d_n = new_n - lam_n[:, g]
                lam_n[:, g] = new_n
                v, w = self._apply(v, w, r[:, g], normal[:, g], d_n)
                vp = self._point_vel(v, w, r[:, g])
                vt = ((vp - other_vel[:, g]) * tangent[:, g]).sum(-1)
                d_t = torch.where(act, -vt / k_t[:, g], torch.zeros_like(vt)) * share
                limit = self.mu * lam_n[:, g]
                new_t = torch.maximum(torch.minimum(lam_t[:, g] + d_t, limit), -limit)
                d_t = new_t - lam_t[:, g]
                lam_t[:, g] = new_t
                v, w = self._apply(v, w, r[:, g], tangent[:, g], d_t)
        # A pinned block (e.g. against a wall) stops the pusher: it can't move into the block faster
        # than the block yields at the contact.
        vp = v[:, None, :] + torch.stack([-w[:, None] * r[..., 1], w[:, None] * r[..., 0]], -1)
        for k in range(2):
            n_k = normal[:, k]
            excess = (u * n_k).sum(-1) - (vp[:, k] * n_k).sum(-1) - torch.clamp(gap[:, k], min=0) / DT
            blocked = active[:, k] & (excess > 0)
            u = u - torch.where(blocked, excess, torch.zeros_like(excess))[:, None] * n_k
        # Integrate: the block moves about its centre of mass; the pusher follows its velocity.
        com_new = com + v * DT
        angle = pose[:, 2] + w * DT
        c, s = torch.cos(angle), torch.sin(angle)
        lx, ly = self.com_local[0], self.com_local[1]
        origin = com_new - torch.stack([lx * c - ly * s, lx * s + ly * c], -1)
        p_new = p + u * DT
        return PushTState(p_new, u, torch.cat([origin, angle[:, None]], -1))

    @staticmethod
    def _point_vel(v, w, r):
        return v[:, None] + torch.stack([-w[:, None] * r[..., 1], w[:, None] * r[..., 0]], -1)

    @staticmethod
    def _apply(v, w, r, direction, d_lam):
        imp = direction * d_lam[..., None]                                # [B,K,2]
        v = v + imp.sum(1) / MASS
        w = w + _cross(r, imp).sum(1) / INERTIA
        return v, w


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
