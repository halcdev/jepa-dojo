"""Concept 1: Great-wave T. A tilted T rides in front of a curling ribbon wave (indigo / cream / vermilion)."""
import math
import numpy as np
from lib import *

PAPER = "#F2EAD8"
INK = "#14243B"
INDIGO = ["#1B3556", "#24476F", "#2F5C8A", "#3E73A3", "#5A8DBA"]
FOAM = "#F7F1E3"
VERM = "#D2462E"
HERO_TEXT_CX, HERO_TEXT_CY = 1200, 300  # hero title block centre (px)


def spiral(cx, cy, r0, phi0, phi1, k, sx=1.0, n=900):
    phi = np.linspace(phi0, phi1, n)
    r = r0 * np.exp(-k * (phi - phi0))
    return np.stack([cx + sx * r * np.cos(phi), cy + r * np.sin(phi)], 1), r, phi


def ribbon(ctx, spine, inner, color):
    poly(ctx, list(map(tuple, spine)) + list(map(tuple, inner[::-1])))
    rgb(ctx, color)
    ctx.fill()


def wave(ctx, cx, cy, r0, sx, k, phi1, nb=5, frac=0.62, seed=3, foam=True):
    spine, r, phi = spiral(cx, cy, r0, math.radians(128), math.radians(phi1), k, sx)
    # offset towards the centre: point = centre + (spine-centre)*(1 - f)
    c = np.array([cx, cy])
    rel = spine - c
    # taper the thickness near the very tip so it curls to a point
    t = np.linspace(0, 1, len(spine))
    taper = np.clip((1 - t) / 0.18, 0, 1) ** 0.7
    edges = [spine]
    for b in range(1, nb + 1):
        f = frac * b / nb * taper
        edges.append(c + rel * (1 - f)[:, None])
    for b in range(nb):
        ribbon(ctx, edges[b], edges[b + 1], INDIGO[b % len(INDIGO)])
    # thin cream rules between bands (gives the woodblock line feel)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for b in range(1, nb):
        e = edges[b]
        m = t < 0.93
        ctx.set_line_width(2.2)
        rgb(ctx, FOAM, 0.55)
        poly(ctx, list(map(tuple, e[m])), close=False)
        ctx.stroke()
    # outline
    ctx.set_line_width(4)
    rgb(ctx, INK)
    poly(ctx, list(map(tuple, spine)) + list(map(tuple, edges[-1][::-1])))
    ctx.stroke()
    if foam:
        # foam claws along the outer crest: lobes that curl forward
        rng = np.random.default_rng(seed)
        d = np.gradient(spine, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        out = np.stack([d[:, 1], -d[:, 0]], 1)  # outward normal (spine runs clockwise on screen)
        # make sure outward points away from centre
        if np.sum(out[300] * rel[300]) < 0:
            out = -out
        idxs = np.where((phi > math.radians(215)) & (phi < math.radians(400)))[0]
        step = 19
        for j, i in enumerate(idxs[::step][::-1]):
            s = math.sin(math.pi * (phi[i] - math.radians(215)) / math.radians(185)) ** 0.6
            L = (20 + 52 * s) * (r[i] / r0) ** 0.35
            wd = L * 0.55
            p, o, dd = spine[i] - out[i] * 3, out[i], d[i]
            bl = p - dd * wd
            br = p + dd * wd
            tip = p + o * L + dd * L * 0.55
            hook = tip - o * L * 0.42 + dd * L * 0.12
            ctx.move_to(*bl)
            ctx.curve_to(*(p - dd * wd * 0.4 + o * L * 0.9), *(tip - dd * L * 0.35), *tip)
            ctx.curve_to(*(tip + dd * L * 0.35 - o * L * 0.05), *(hook + dd * L * 0.25), *hook)
            ctx.curve_to(*(hook - dd * L * 0.15 + o * L * 0.05), *(br + o * L * 0.25), *br)
            ctx.close_path()
            rgb(ctx, FOAM)
            ctx.fill_preserve()
            rgb(ctx, INK)
            ctx.set_line_width(2.6)
            ctx.stroke()
        # spray dots
        for _ in range(70):
            i = rng.choice(idxs)
            dist = rng.uniform(30, 120) * (r[i] / r0) ** 0.3
            p = spine[i] + out[i] * dist + d[i] * rng.uniform(-10, 40)
            rr = rng.uniform(2, 6.5) * (1 - dist / 160)
            rgb(ctx, FOAM)
            ctx.arc(p[0], p[1], rr, 0, 2 * math.pi)
            ctx.fill_preserve()
            rgb(ctx, INK)
            ctx.set_line_width(1.6)
            ctx.stroke()
    return spine, edges


def seigaiha_band(ctx, y0, rad, color_bg, color_line, w=W, rows=3):
    """Rows of seigaiha (overlapping concentric arcs) from y0 down to bottom."""
    ny = rows
    for row in range(ny + 1):
        y = y0 + row * rad * 0.5
        off = (row % 2) * rad
        for i in range(-1, int(w / (2 * rad)) + 2):
            x = i * 2 * rad + off
            for k, f in enumerate([1.0, 0.78, 0.56, 0.34]):
                ctx.arc(x, y + rad * 0.5, rad * f, math.pi, 2 * math.pi)
                ctx.close_path()
                rgb(ctx, color_bg if k % 2 == 0 else color_line)
                ctx.fill()


def draw(ctx, w=W, h=H, with_text=True, hero=False):
    """hero=True: the repo hero variant (band flush to the bottom edge, bigger centred title, no rule/tagline)."""
    card_clip(ctx, w, h)
    rgb(ctx, PAPER)
    ctx.paint()
    # soft sun disc behind the wave
    rgb(ctx, "#E9C9A3")
    ctx.arc(430 * w / W, 210, 150, 0, 2 * math.pi)
    ctx.fill()
    # back small wave for depth
    # main wave
    wave(ctx, 470, 400, 560, 1.32, 0.36, 545, nb=5, frac=0.6, seed=3)
    # sea band at the bottom
    ctx.save()
    rad = 22
    rows = int(math.ceil((h - 566) / (rad * 0.5))) + 2 if hero else 4  # hero: rows run past the bottom edge
    seigaiha_band(ctx, 566, rad, "#24476F", "#F2EAD8", w=w, rows=rows)
    ctx.restore()
    rgb(ctx, INK)
    ctx.rectangle(0, 564, w, 3)
    ctx.fill()

    # the T, tilted, riding in front of the curl
    cx, cy, size, ang = 640, 318, 290, -17
    # motion streaks behind the T (wind lines)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for i, (dy, ln) in enumerate([(-95, 170), (-40, 120), (20, 200), (75, 140)]):
        rgb(ctx, INK, 0.85)
        ctx.set_line_width(5)
        x1 = cx - 160
        ctx.move_to(x1 - ln, cy + dy + ln * 0.18)
        ctx.curve_to(x1 - ln * 0.5, cy + dy + ln * 0.05, x1 - ln * 0.2, cy + dy, x1, cy + dy - 8)
        ctx.stroke()
    # shadow
    t_path(ctx, cx + 12, cy + 14, size, ang, radius=6)
    rgb(ctx, INK)
    ctx.fill()
    t_path(ctx, cx, cy, size, ang, radius=6)
    rgb(ctx, VERM)
    ctx.fill_preserve()
    rgb(ctx, INK)
    ctx.set_line_width(5)
    ctx.stroke()
    # highlight bevel line on the bar
    pts = t_points(cx, cy, size, ang)
    ctx.set_line_width(3)
    rgb(ctx, "#F7C3A8", 0.9)
    a, b = pts[0], pts[1]
    sh = 10
    an = math.radians(ang)
    nx, ny = -math.sin(an), math.cos(an)
    ctx.move_to(a[0] + nx * sh + (b[0] - a[0]) * 0.05, a[1] + ny * sh + (b[1] - a[1]) * 0.05)
    ctx.line_to(a[0] + nx * sh + (b[0] - a[0]) * 0.6, a[1] + ny * sh + (b[1] - a[1]) * 0.6)
    ctx.stroke()

    if with_text and hero:
        font, pitch, cy_t, cx_t = "URW Gothic Semi-Bold 160", 188, HERO_TEXT_CY, HERO_TEXT_CX
        bw = max(text_size(ctx, s_, font, 4)[0] for s_ in ("JEPA", "DOJO"))
        capw, caph = text_size(ctx, "E", font)
        tx = cx_t - bw / 2
        # two cap-height lines `pitch` apart, block centred on cy_t
        base1 = cy_t - (pitch + caph) / 2 + caph
        text(ctx, "JEPA", font, tx, base1, INK, spacing=4, anchor="lB")
        text(ctx, "DOJO", font, tx, base1 + pitch, VERM, spacing=4, anchor="lB")
    elif with_text:
        tx = 1010
        x0, y0, bw, bh = text(ctx, "JEPA", "URW Gothic Semi-Bold 128", tx, 225, INK, spacing=4, anchor="lB")
        text(ctx, "DOJO", "URW Gothic Semi-Bold 128", tx, 375, VERM, spacing=4, anchor="lB")
        rgb(ctx, INK)
        ctx.rectangle(tx + 2, 408, 470, 4)
        ctx.fill()
        text(ctx, "WHERE WORLD MODELS TRAIN", "IBM Plex Mono Medium 21", tx + 2, 432, INK, spacing=4.2, anchor="lt")
    paper(ctx, w, h, seed=4, strength=0.9)


if __name__ == "__main__":
    s, c = new()
    draw(c)
    save(s, "c1_wave.png")
