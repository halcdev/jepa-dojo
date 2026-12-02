"""Fast Push-T physics: the same model as `sim.py`, as one NVIDIA Warp kernel.

`sim.py` is the readable reference. This file does the same arithmetic, one GPU (or CPU) thread per
environment, with a whole action (all physics substeps and solver passes) inside a single kernel
launch. `tests/test_warp.py` checks that both agree.

Two kernels, the same physics:
  - "active" (default): the narrow phase tests all 34 candidate contacts (2 pusher-box, 8 corners x 4
    walls) in registers and keeps only the active ones (gap < margin, as in sim.py) in a per-thread list
    with room for all 34, so nothing can be dropped; the solver walks that list. An inactive contact adds
    exactly zero impulse in sim.py and in the dense kernel, so skipping it changes no arithmetic. On the
    CPU the two kernels agree bit for bit (tests/test_warp.py; the saved play data regenerates exactly).
    On a GPU the compiler fuses multiply-adds differently in the two kernels, so states differ in the last
    bits (one step from saved expert states: under 1e-3 px; saved expert runs replayed: same solves, same
    solve steps), and chaotic contact-rich rollouts drift apart over hundreds of
    steps, as they already do between cards and between CPU and GPU. The same kernel also runs a whole
    candidate action sequence and the expert planner's cost in one launch (`rollout`, used by
    expert.TrueSimPlanner(fused=True)).
  - "dense": the original kernel, which walks all 34 candidates through global scratch [NC, B] 16 x 4
    times per substep although ~99% are inactive (97% of its time). Kept for
    comparison and rollback: WarpPushT(..., kernel="dense") or JEPA_DOJO_PUSHT_PRO_KERNEL=dense in the environment.

Tensors go in and out as PyTorch tensors (shared memory, no copies):
    sim = WarpPushT(batch, device="cuda")
    pos, vel, pose = sim.step(pos, vel, pose, actions)
"""
from __future__ import annotations

import math
import os

import torch
import warp as wp

from . import sim as ref

wp.config.quiet = True
wp.init()
NC = 34                     # contacts per environment: 2 pusher-box, 8 corners x 4 walls


@wp.func
def cross2(ax: float, ay: float, bx: float, by: float):
    return ax * by - ay * bx


@wp.func
def sgn(x: float):
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    return 0.0


@wp.kernel
def step_kernel(
    pos: wp.array2d(dtype=float), vel: wp.array2d(dtype=float), pose: wp.array2d(dtype=float),
    action: wp.array2d(dtype=float), relative: int, mu: float, iterations: int,
    boxes: wp.array2d(dtype=float), corners: wp.array2d(dtype=float),
    com_lx: float, com_ly: float, mass: float, inertia: float,
    # per-environment scratch, [NC, B]: contact-major, so neighbouring threads (environments) read
    # neighbouring addresses. Env-major [B, NC] made every read a separate cache line; once the scratch
    # outgrew the L2 cache (6 MB on an A40, 40 MB on an A100) the kernel slowed up to 8x (diag_gpu.py).
    gap: wp.array2d(dtype=float), cpx: wp.array2d(dtype=float), cpy: wp.array2d(dtype=float),
    nx_: wp.array2d(dtype=float), ny_: wp.array2d(dtype=float), act: wp.array2d(dtype=int),
    lam_n: wp.array2d(dtype=float), lam_t: wp.array2d(dtype=float),
    dn: wp.array2d(dtype=float), dt_: wp.array2d(dtype=float),
):
    i = wp.tid()
    DT = float(0.01)
    px = pos[i, 0]
    py = pos[i, 1]
    ux = vel[i, 0]
    uy = vel[i, 1]
    bx0 = pose[i, 0]
    by0 = pose[i, 1]
    ang = pose[i, 2]
    tx = action[i, 0]
    ty = action[i, 1]
    if relative == 1:
        tx = px + action[i, 0] * 100.0
        ty = py + action[i, 1] * 100.0
    lo = 7.0 + 15.0
    hi = 504.0 - 15.0
    for _s in range(10):
        # PD control and the walls' limit on the pusher.
        ux = ux + (100.0 * (tx - px) - 20.0 * ux) * DT
        uy = uy + (100.0 * (ty - py) - 20.0 * uy) * DT
        ux = wp.max(wp.min(ux, (hi - px) / DT), (lo - px) / DT)
        uy = wp.max(wp.min(uy, (hi - py) / DT), (lo - py) / DT)
        c = wp.cos(ang)
        s = wp.sin(ang)
        # Pusher against each of the T's two boxes.
        dx = px - bx0
        dy = py - by0
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        for k in range(2):
            bcx = boxes[k, 0]
            bcy = boxes[k, 1]
            hw = boxes[k, 2]
            hh = boxes[k, 3]
            qx = lx - bcx
            qy = ly - bcy
            ox = wp.abs(qx) - hw
            oy = wp.abs(qy) - hh
            outside = (ox > 0.0) or (oy > 0.0)
            push_x = ox > oy
            ppx = float(0.0)
            ppy = float(0.0)
            nlx = float(0.0)
            nly = float(0.0)
            sd = float(0.0)
            if outside:
                ppx = wp.clamp(qx, -hw, hw)
                ppy = wp.clamp(qy, -hh, hh)
                vx = qx - ppx
                vy = qy - ppy
                dist = wp.sqrt(vx * vx + vy * vy + 1.0e-12)
                nlx = vx / dist
                nly = vy / dist
                sd = dist
            else:
                if push_x:
                    ppx = sgn(qx) * hw
                    ppy = qy
                    nlx = sgn(qx)
                    nly = float(0.0)
                else:
                    ppx = qx
                    ppy = sgn(qy) * hh
                    nlx = float(0.0)
                    nly = sgn(qy)
                sd = -wp.min(-ox, -oy)
            gap[k, i] = sd - 15.0
            wx = ppx + bcx
            wy = ppy + bcy
            cpx[k, i] = wx * c - wy * s + bx0
            cpy[k, i] = wx * s + wy * c + by0
            nx_[k, i] = -(nlx * c - nly * s)
            ny_[k, i] = -(nlx * s + nly * c)
        # Corners against walls (left, right, top, bottom), in the same order as sim.py.
        for k in range(8):
            wxc = corners[k, 0] * c - corners[k, 1] * s + bx0
            wyc = corners[k, 0] * s + corners[k, 1] * c + by0
            for wall in range(4):
                j = 2 + k * 4 + wall
                cpx[j, i] = wxc
                cpy[j, i] = wyc
                if wall == 0:
                    gap[j, i] = wxc - 7.0
                    nx_[j, i] = 1.0
                    ny_[j, i] = 0.0
                elif wall == 1:
                    gap[j, i] = 504.0 - wxc
                    nx_[j, i] = -1.0
                    ny_[j, i] = 0.0
                elif wall == 2:
                    gap[j, i] = wyc - 7.0
                    nx_[j, i] = 0.0
                    ny_[j, i] = 1.0
                else:
                    gap[j, i] = 504.0 - wyc
                    nx_[j, i] = 0.0
                    ny_[j, i] = -1.0
        margin = 2.0 + wp.sqrt(ux * ux + uy * uy) * DT
        comx = bx0 + com_lx * c - com_ly * s
        comy = by0 + com_lx * s + com_ly * c
        for j in range(NC):
            act[j, i] = int(gap[j, i] < margin)
            lam_n[j, i] = 0.0
            lam_t[j, i] = 0.0
        v_x = float(0.0)
        v_y = float(0.0)
        w = float(0.0)
        # Solver schedule: (pusher group, wall group) x iterations, then wall group alone x iterations.
        for it in range(2 * iterations):
            g_start = int(0)
            if it >= iterations:
                g_start = int(1)
            for g in range(g_start, 2):
                j0 = int(0)
                j1 = int(2)
                if g == 1:
                    j0 = int(2)
                    j1 = NC
                count = int(0)
                for j in range(j0, j1):
                    count += act[j, i]
                share = 1.0 / float(wp.max(count, 1))
                # normal impulses, all contacts in the group from the same velocity
                for j in range(j0, j1):
                    rx = cpx[j, i] - comx
                    ry = cpy[j, i] - comy
                    ovx = float(0.0)
                    ovy = float(0.0)
                    if j < 2:
                        ovx = ux
                        ovy = uy
                    vpx = v_x - w * ry - ovx
                    vpy = v_y + w * rx - ovy
                    n_x = nx_[j, i]
                    n_y = ny_[j, i]
                    vn = vpx * n_x + vpy * n_y
                    rn = cross2(rx, ry, n_x, n_y)
                    kn = 1.0 / mass + rn * rn / inertia
                    g_ = gap[j, i]
                    bias = -0.2 * g_ / DT
                    if g_ > 0.0:
                        bias = -g_ / DT
                    d = float(0.0)
                    if act[j, i] == 1:
                        d = (bias - vn) / kn * share
                    new_n = wp.max(lam_n[j, i] + d, 0.0)
                    dn[j, i] = new_n - lam_n[j, i]
                    lam_n[j, i] = new_n
                for j in range(j0, j1):
                    rx = cpx[j, i] - comx
                    ry = cpy[j, i] - comy
                    ix = nx_[j, i] * dn[j, i]
                    iy = ny_[j, i] * dn[j, i]
                    v_x += ix / mass
                    v_y += iy / mass
                    w += cross2(rx, ry, ix, iy) / inertia
                # friction impulses
                for j in range(j0, j1):
                    rx = cpx[j, i] - comx
                    ry = cpy[j, i] - comy
                    ovx = float(0.0)
                    ovy = float(0.0)
                    if j < 2:
                        ovx = ux
                        ovy = uy
                    t_x = -ny_[j, i]
                    t_y = nx_[j, i]
                    vpx = v_x - w * ry - ovx
                    vpy = v_y + w * rx - ovy
                    vt = vpx * t_x + vpy * t_y
                    rt = cross2(rx, ry, t_x, t_y)
                    kt = 1.0 / mass + rt * rt / inertia
                    d = float(0.0)
                    if act[j, i] == 1:
                        d = -vt / kt * share
                    lim = mu * lam_n[j, i]
                    new_t = wp.max(wp.min(lam_t[j, i] + d, lim), -lim)
                    dt_[j, i] = new_t - lam_t[j, i]
                    lam_t[j, i] = new_t
                for j in range(j0, j1):
                    rx = cpx[j, i] - comx
                    ry = cpy[j, i] - comy
                    ix = -ny_[j, i] * dt_[j, i]
                    iy = nx_[j, i] * dt_[j, i]
                    v_x += ix / mass
                    v_y += iy / mass
                    w += cross2(rx, ry, ix, iy) / inertia
        # A pinned block stops the pusher.
        for k in range(2):
            rx = cpx[k, i] - comx
            ry = cpy[k, i] - comy
            vpx = v_x - w * ry
            vpy = v_y + w * rx
            n_x = nx_[k, i]
            n_y = ny_[k, i]
            excess = (ux * n_x + uy * n_y) - (vpx * n_x + vpy * n_y) - wp.max(gap[k, i], 0.0) / DT
            if act[k, i] == 1 and excess > 0.0:
                ux = ux - excess * n_x
                uy = uy - excess * n_y
        # Integrate.
        ncx = comx + v_x * DT
        ncy = comy + v_y * DT
        ang = ang + w * DT
        c2 = wp.cos(ang)
        s2 = wp.sin(ang)
        bx0 = ncx - (com_lx * c2 - com_ly * s2)
        by0 = ncy - (com_lx * s2 + com_ly * c2)
        px = px + ux * DT
        py = py + uy * DT
    pos[i, 0] = px
    pos[i, 1] = py
    vel[i, 0] = ux
    vel[i, 1] = uy
    pose[i, 0] = bx0
    pose[i, 1] = by0
    pose[i, 2] = ang



# ---------------------------------------------------------------- the active-contact kernel

vecC = wp.types.vector(length=NC, dtype=wp.float32)    # one slot per candidate: the list can never overflow
TWO_PI = wp.constant(2.0 * math.pi)


@wp.func
def wrap_angle(a: float):
    """tasks.wrap_angle: torch.remainder(a + pi, 2 pi) - pi."""
    x = a + 3.141592653589793
    return x - TWO_PI * wp.floor(x / TWO_PI) - 3.141592653589793


@wp.func
def pusher_box(px: float, py: float, bx0: float, by0: float, c: float, s: float,
               bcx: float, bcy: float, hw: float, hh: float):
    """The pusher against one box of the T, as step_kernel (and sim._pusher_box_contacts): signed distance of the
    pusher's centre to the box, contact point on the box (world) and the normal into the block (world)."""
    dx = px - bx0
    dy = py - by0
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    qx = lx - bcx
    qy = ly - bcy
    ox = wp.abs(qx) - hw
    oy = wp.abs(qy) - hh
    outside = (ox > 0.0) or (oy > 0.0)
    push_x = ox > oy
    ppx = float(0.0)
    ppy = float(0.0)
    nlx = float(0.0)
    nly = float(0.0)
    sd = float(0.0)
    if outside:
        ppx = wp.clamp(qx, -hw, hw)
        ppy = wp.clamp(qy, -hh, hh)
        vx = qx - ppx
        vy = qy - ppy
        dist = wp.sqrt(vx * vx + vy * vy + 1.0e-12)
        nlx = vx / dist
        nly = vy / dist
        sd = dist
    else:
        if push_x:
            ppx = sgn(qx) * hw
            ppy = qy
            nlx = sgn(qx)
            nly = float(0.0)
        else:
            ppx = qx
            ppy = sgn(qy) * hh
            nlx = float(0.0)
            nly = sgn(qy)
        sd = -wp.min(-ox, -oy)
    wx = ppx + bcx
    wy = ppy + bcy
    return sd, wx * c - wy * s + bx0, wx * s + wy * c + by0, -(nlx * c - nly * s), -(nlx * s + nly * c)


@wp.func
def pose_cost(bx0: float, by0: float, ang: float, gcx: float, gcy: float, gang: float,
              com_lx: float, com_ly: float, angle_px: float):
    """expert.pose_cost: distance between the centres of mass + angle_px x |wrapped angle error|."""
    c = wp.cos(ang)
    s = wp.sin(ang)
    dx = bx0 + com_lx * c - com_ly * s - gcx
    dy = by0 + com_lx * s + com_ly * c - gcy
    return wp.sqrt(dx * dx + dy * dy) + angle_px * wp.abs(wrap_angle(ang - gang))


@wp.kernel(enable_backward=False)
def active_kernel(
    pos0: wp.array2d(dtype=float), vel0: wp.array2d(dtype=float), pose0: wp.array2d(dtype=float),
    seqs: wp.array3d(dtype=float), n_samples: int, repeat: int, relative: int, mu: float, iterations: int,
    boxes: wp.array2d(dtype=float), corners: wp.array2d(dtype=float),
    com_lx: float, com_ly: float, mass: float, inertia: float,
    with_cost: int, goal: wp.array2d(dtype=float), end_w: float, reach_w: float, bonus: float,
    in_pos: float, in_ang: float, angle_px: float, cost: wp.array(dtype=float),
    with_final: int, pos_f: wp.array2d(dtype=float), vel_f: wp.array2d(dtype=float),
    pose_f: wp.array2d(dtype=float),
):
    """Thread e runs action sequence seqs[e] (horizon decisions, each held `repeat` steps) from the state of task
    e // n_samples. step() is horizon 1, repeat 1, n_samples 1. The physics is step_kernel's, contact for contact,
    over the active contacts only and in step_kernel's order, so every sum adds the same terms in the same order
    (step_kernel's inactive contacts add exact zeros)."""
    e = wp.tid()
    k0 = e // n_samples
    DT = float(0.01)
    px = pos0[k0, 0]
    py = pos0[k0, 1]
    ux = vel0[k0, 0]
    uy = vel0[k0, 1]
    bx0 = pose0[k0, 0]
    by0 = pose0[k0, 1]
    ang = pose0[k0, 2]
    # the active-contact list: lever arm from the centre of mass, normal, gap, effective masses, impulses
    lrx = vecC()
    lry = vecC()
    lnx = vecC()
    lny = vecC()
    lgap = vecC()
    lkn = vecC()
    lkt = vecC()
    lam_n = vecC()
    lam_t = vecC()
    dl = vecC()
    gcx = float(0.0)
    gcy = float(0.0)
    gang = float(0.0)
    if with_cost == 1:
        gc = wp.cos(goal[k0, 2])
        gs = wp.sin(goal[k0, 2])
        gcx = goal[k0, 0] + com_lx * gc - com_ly * gs
        gcy = goal[k0, 1] + com_lx * gs + com_ly * gc
        gang = goal[k0, 2]
    horizon = seqs.shape[1]
    steps = float(horizon * repeat)
    total = float(0.0)
    reach = float(0.0)
    lo = 7.0 + 15.0
    hi = 504.0 - 15.0
    for h in range(horizon):
        for _r in range(repeat):
            tx = seqs[e, h, 0]
            ty = seqs[e, h, 1]
            if relative == 1:
                tx = px + seqs[e, h, 0] * 100.0
                ty = py + seqs[e, h, 1] * 100.0
            for _s in range(10):
                # PD control and the walls' limit on the pusher.
                ux = ux + (100.0 * (tx - px) - 20.0 * ux) * DT
                uy = uy + (100.0 * (ty - py) - 20.0 * uy) * DT
                ux = wp.max(wp.min(ux, (hi - px) / DT), (lo - px) / DT)
                uy = wp.max(wp.min(uy, (hi - py) / DT), (lo - py) / DT)
                c = wp.cos(ang)
                s = wp.sin(ang)
                margin = 2.0 + wp.sqrt(ux * ux + uy * uy) * DT
                comx = bx0 + com_lx * c - com_ly * s
                comy = by0 + com_lx * s + com_ly * c
                n = int(0)
                # Pusher against each of the T's two boxes (list slots 0 .. n_p-1).
                for kb in range(2):
                    sd, cx, cy, n_x, n_y = pusher_box(px, py, bx0, by0, c, s, boxes[kb, 0], boxes[kb, 1],
                                                      boxes[kb, 2], boxes[kb, 3])
                    g_ = sd - 15.0
                    if g_ < margin:
                        rx = cx - comx
                        ry = cy - comy
                        rn = cross2(rx, ry, n_x, n_y)
                        rt = cross2(rx, ry, -n_y, n_x)
                        lrx[n] = rx
                        lry[n] = ry
                        lnx[n] = n_x
                        lny[n] = n_y
                        lgap[n] = g_
                        lkn[n] = 1.0 / mass + rn * rn / inertia
                        lkt[n] = 1.0 / mass + rt * rt / inertia
                        lam_n[n] = 0.0
                        lam_t[n] = 0.0
                        n += 1
                n_p = n
                # Corners against walls (left, right, top, bottom), in sim.py's order.
                for kc in range(8):
                    wxc = corners[kc, 0] * c - corners[kc, 1] * s + bx0
                    wyc = corners[kc, 0] * s + corners[kc, 1] * c + by0
                    for wall in range(4):
                        g_ = float(0.0)
                        n_x = float(0.0)
                        n_y = float(0.0)
                        if wall == 0:
                            g_ = wxc - 7.0
                            n_x = 1.0
                        elif wall == 1:
                            g_ = 504.0 - wxc
                            n_x = -1.0
                        elif wall == 2:
                            g_ = wyc - 7.0
                            n_y = 1.0
                        else:
                            g_ = 504.0 - wyc
                            n_y = -1.0
                        if g_ < margin:
                            rx = wxc - comx
                            ry = wyc - comy
                            rn = cross2(rx, ry, n_x, n_y)
                            rt = cross2(rx, ry, -n_y, n_x)
                            lrx[n] = rx
                            lry[n] = ry
                            lnx[n] = n_x
                            lny[n] = n_y
                            lgap[n] = g_
                            lkn[n] = 1.0 / mass + rn * rn / inertia
                            lkt[n] = 1.0 / mass + rt * rt / inertia
                            lam_n[n] = 0.0
                            lam_t[n] = 0.0
                            n += 1
                v_x = float(0.0)
                v_y = float(0.0)
                w = float(0.0)
                if n > 0:
                    # Solver schedule: (pusher group, wall group) x iterations, then wall group alone x iterations.
                    for it in range(2 * iterations):
                        g_start = int(0)
                        if it >= iterations:
                            g_start = int(1)
                        for g in range(g_start, 2):
                            j0 = int(0)
                            j1 = n_p
                            if g == 1:
                                j0 = n_p
                                j1 = n
                            if j1 > j0:
                                share = 1.0 / float(j1 - j0)
                                # normal impulses, all contacts in the group from the same velocity
                                for j in range(j0, j1):
                                    rx = lrx[j]
                                    ry = lry[j]
                                    ovx = float(0.0)
                                    ovy = float(0.0)
                                    if g == 0:
                                        ovx = ux
                                        ovy = uy
                                    vpx = v_x - w * ry - ovx
                                    vpy = v_y + w * rx - ovy
                                    vn = vpx * lnx[j] + vpy * lny[j]
                                    g_ = lgap[j]
                                    bias = -0.2 * g_ / DT
                                    if g_ > 0.0:
                                        bias = -g_ / DT
                                    d = float(0.0)
                                    if lkn[j] > 0.0:
                                        # Always true (kn >= 1 / mass); mirrors step_kernel's `if act` so d is rounded
                                        # before the add, as there (GPU results still differ in the last bits).
                                        d = (bias - vn) / lkn[j] * share
                                    new_n = wp.max(lam_n[j] + d, 0.0)
                                    dl[j] = new_n - lam_n[j]
                                    lam_n[j] = new_n
                                for j in range(j0, j1):
                                    ix = lnx[j] * dl[j]
                                    iy = lny[j] * dl[j]
                                    v_x += ix / mass
                                    v_y += iy / mass
                                    w += cross2(lrx[j], lry[j], ix, iy) / inertia
                                # friction impulses
                                for j in range(j0, j1):
                                    rx = lrx[j]
                                    ry = lry[j]
                                    ovx = float(0.0)
                                    ovy = float(0.0)
                                    if g == 0:
                                        ovx = ux
                                        ovy = uy
                                    t_x = -lny[j]
                                    t_y = lnx[j]
                                    vpx = v_x - w * ry - ovx
                                    vpy = v_y + w * rx - ovy
                                    vt = vpx * t_x + vpy * t_y
                                    d = float(0.0)
                                    if lkt[j] > 0.0:                # as above
                                        d = -vt / lkt[j] * share
                                    lim = mu * lam_n[j]
                                    new_t = wp.max(wp.min(lam_t[j] + d, lim), -lim)
                                    dl[j] = new_t - lam_t[j]
                                    lam_t[j] = new_t
                                for j in range(j0, j1):
                                    ix = -lny[j] * dl[j]
                                    iy = lnx[j] * dl[j]
                                    v_x += ix / mass
                                    v_y += iy / mass
                                    w += cross2(lrx[j], lry[j], ix, iy) / inertia
                    # A pinned block stops the pusher.
                    for j in range(n_p):
                        vpx = v_x - w * lry[j]
                        vpy = v_y + w * lrx[j]
                        n_x = lnx[j]
                        n_y = lny[j]
                        excess = (ux * n_x + uy * n_y) - (vpx * n_x + vpy * n_y) - wp.max(lgap[j], 0.0) / DT
                        if excess > 0.0:
                            ux = ux - excess * n_x
                            uy = uy - excess * n_y
                # Integrate.
                ncx = comx + v_x * DT
                ncy = comy + v_y * DT
                ang = ang + w * DT
                c2 = wp.cos(ang)
                s2 = wp.sin(ang)
                bx0 = ncx - (com_lx * c2 - com_ly * s2)
                by0 = ncy - (com_lx * s2 + com_ly * c2)
                px = px + ux * DT
                py = py + uy * DT
            if with_cost == 1:
                # expert.TrueSimPlanner.rollout_cost, per step: pose cost and the pusher's reach gap
                total += pose_cost(bx0, by0, ang, gcx, gcy, gang, com_lx, com_ly, angle_px) / steps
                c = wp.cos(ang)
                s = wp.sin(ang)
                sd0, a0, b0, c0, d0 = pusher_box(px, py, bx0, by0, c, s, boxes[0, 0], boxes[0, 1], boxes[0, 2], boxes[0, 3])
                sd1, a1, b1, c1, d1 = pusher_box(px, py, bx0, by0, c, s, boxes[1, 0], boxes[1, 1], boxes[1, 2], boxes[1, 3])
                reach += wp.max(wp.min(sd0, sd1) - 15.0, 0.0) / steps
    if with_cost == 1:
        end = pose_cost(bx0, by0, ang, gcx, gcy, gang, com_lx, com_ly, angle_px)
        c = wp.cos(ang)
        s = wp.sin(ang)
        dx = bx0 + com_lx * c - com_ly * s - gcx
        dy = by0 + com_lx * s + com_ly * c - gcy
        inside = float(0.0)
        if wp.sqrt(dx * dx + dy * dy) <= in_pos and wp.abs(wrap_angle(ang - gang)) <= in_ang:
            inside = 1.0
        cost[e] = total + end_w * end + reach_w * reach - bonus * inside
    if with_final == 1:
        pos_f[e, 0] = px
        pos_f[e, 1] = py
        vel_f[e, 0] = ux
        vel_f[e, 1] = uy
        pose_f[e, 0] = bx0
        pose_f[e, 1] = by0
        pose_f[e, 2] = ang


KERNELS = ("active", "dense")
DEFAULT_KERNEL = "active"


CUDA_HINT = (
    "Warp sees no CUDA device, but PyTorch does. The default warp-lang wheel needs an NVIDIA driver from the R580 "
    "series or newer (CUDA 13). With an older driver, install Warp's CUDA 12 build:\n"
    '  pip install "warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.19.0/'
    'warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl"')


def warp_device(device):
    """The Warp device for a torch device: "cpu", or "cuda:N" for the same GPU the tensors live on."""
    d = torch.device(device)
    if d.type != "cuda":
        return "cpu"
    if wp.get_cuda_device_count() == 0:
        raise RuntimeError(CUDA_HINT if torch.cuda.is_available() else "no CUDA device; use device='cpu'")
    return f"cuda:{d.index if d.index is not None else torch.cuda.current_device()}"


def kernel_from_env():
    """The kernel WarpPushT uses when none is given: JEPA_DOJO_PUSHT_PRO_KERNEL if set, else DEFAULT_KERNEL."""
    return os.environ.get("JEPA_DOJO_PUSHT_PRO_KERNEL") or DEFAULT_KERNEL


class WarpPushT:
    """Push-T on a GPU (or CPU). kernel: "active" (the default; the environment variable JEPA_DOJO_PUSHT_PRO_KERNEL overrides
    the default) or "dense" (the original kernel, for comparison and rollback). Both give the same states."""

    def __init__(self, batch, device="cuda", mu=0.3, iterations=8, relative=True, kernel=None):
        self.batch, self.mu, self.iterations, self.relative = batch, mu, iterations, relative
        self.kernel = kernel or kernel_from_env()
        if self.kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {KERNELS}, not {self.kernel!r}")
        self.tdev = torch.device(device)
        self.wdev = warp_device(self.tdev)
        f = lambda *shape: torch.zeros(*shape, device=self.tdev, dtype=torch.float32)
        self.boxes = torch.tensor(ref.T_BOXES, device=self.tdev, dtype=torch.float32)
        corners = []
        for bx, by, hw, hh in ref.T_BOXES:
            corners += [(bx - hw, by - hh), (bx + hw, by - hh), (bx + hw, by + hh), (bx - hw, by + hh)]
        self.corners = torch.tensor(corners, device=self.tdev, dtype=torch.float32)
        self._none = (f(1, 3), f(1), f(1, 2))                  # unused inputs: goal, cost, final states
        if self.kernel == "dense":
            self.scratch = [f(NC, batch) for _ in range(5)] + [torch.zeros(NC, batch, device=self.tdev, dtype=torch.int32)] \
                + [f(NC, batch) for _ in range(4)]

    def _physics(self):
        return [int(self.relative), float(self.mu), int(self.iterations), wp.from_torch(self.boxes),
                wp.from_torch(self.corners), float(ref.COM_LOCAL[0]), float(ref.COM_LOCAL[1]), float(ref.MASS),
                float(ref.INERTIA)]

    def step(self, pos, vel, pose, actions):
        """Advance every environment by one action. Returns new (pos, vel, pose) tensors."""
        pos, vel, pose = pos.contiguous().clone(), vel.contiguous().clone(), pose.contiguous().clone()
        # A NaN action would poison the pusher position and let the block pass through a wall .
        actions = torch.nan_to_num(actions.to(self.tdev, torch.float32), nan=0.0, posinf=1.0, neginf=-1.0).contiguous()
        w = lambda t: wp.from_torch(t)
        if self.kernel == "active":
            if pos.shape[0]:
                goal, cost, _ = self._none
                wp.launch(active_kernel, dim=pos.shape[0], device=self.wdev, inputs=[
                    w(pos), w(vel), w(pose), w(actions.reshape(-1, 1, 2)), 1, 1, *self._physics(),
                    0, w(goal), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, w(cost), 1, w(pos), w(vel), w(pose)])
            return pos, vel, pose
        g, cx, cy, nx, ny, act, ln, lt, dn, dt = (w(t) for t in self.scratch)
        wp.launch(step_kernel, dim=pos.shape[0], device=self.wdev, inputs=[
            w(pos), w(vel), w(pose), w(actions), int(self.relative), float(self.mu), int(self.iterations),
            w(self.boxes), w(self.corners), float(ref.COM_LOCAL[0]), float(ref.COM_LOCAL[1]),
            float(ref.MASS), float(ref.INERTIA), g, cx, cy, nx, ny, act, ln, lt, dn, dt])
        return pos, vel, pose

    def rollout(self, pos, vel, pose, seqs, repeat=1, goal=None, end_weight=2.0, reach_weight=0.2,
                inside_bonus=50.0, in_pos=16.0, in_angle=math.radians(16.0), angle_px=60.0, final=False):
        """Run action sequences seqs [T*N, H, 2] (task k's N samples adjacent; each decision held `repeat` steps)
        from per-task states pos/vel [T,2], pose [T,3], in one launch (the "active" kernel only).

        With goal [T,3] it returns the expert planner's cost [T*N] (expert.TrueSimPlanner.rollout_cost: mean pose
        cost over the steps + end_weight x end pose cost + reach_weight x mean pusher-block gap - inside_bonus when
        the end is within in_pos px and in_angle rad). final=True also returns the final (pos, vel, pose)."""
        if self.kernel != "active":
            raise ValueError("rollout needs the active kernel")
        f32 = lambda x: x.to(self.tdev, torch.float32).contiguous()
        pos, vel, pose = f32(pos).reshape(-1, 2), f32(vel).reshape(-1, 2), f32(pose).reshape(-1, 3)
        seqs = torch.nan_to_num(f32(seqs), nan=0.0, posinf=1.0, neginf=-1.0)
        E, T = seqs.shape[0], pos.shape[0]
        if seqs.dim() != 3 or seqs.shape[2] != 2 or T == 0 or E % T:
            raise ValueError(f"seqs must be [T*N, H, 2] for T = {T} tasks, got {tuple(seqs.shape)}")
        z = lambda *s: torch.zeros(*s, device=self.tdev, dtype=torch.float32)
        cost = z(E) if goal is not None else self._none[1]
        g = f32(goal).reshape(-1, 3) if goal is not None else self._none[0]
        pf, vf, qf = (z(E, 2), z(E, 2), z(E, 3)) if final else (self._none[2], self._none[2], self._none[0])
        if E:
            w = lambda t: wp.from_torch(t)
            wp.launch(active_kernel, dim=E, device=self.wdev, inputs=[
                w(pos), w(vel), w(pose), w(seqs), E // T, int(repeat), *self._physics(),
                int(goal is not None), w(g), float(end_weight), float(reach_weight), float(inside_bonus),
                float(in_pos), float(in_angle), float(angle_px), w(cost), int(final), w(pf), w(vf), w(qf)])
        out = ((cost,) if goal is not None else ()) + ((pf, vf, qf) if final else ())
        return out[0] if len(out) == 1 else out
