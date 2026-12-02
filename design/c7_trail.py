"""Concept 7: Trajectory. The T sweeps along a long curve, leaving rotating echoes, and lands exactly in its
green goal outline. Modern, dark, a bit of glow: 'plan, push, arrive'."""
import math
import numpy as np
from lib import *

BG0, BG1 = "#0A0E19", "#141A2E"
BLUE = "#4169E1"
GREEN = "#90EE90"
SLATE = "#C9D3DE"


def bez(p0, p1, p2, p3, t):
    t = np.asarray(t)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


GOAL = (640, 300)
P_CONCEPT = [(-80, 520), (260, 720), (300, 260), (600, 300)]   # curve runs in from off-frame
P_HERO = [(40, 520), (300, 690), (320, 260), (600, 300)]       # whole curve inside the art box


def background(ctx, w=W, h=H):
    card_clip(ctx, w, h)
    g = cairo.LinearGradient(0, 0, w, h)
    g.add_color_stop_rgba(0, *hexc(BG0))
    g.add_color_stop_rgba(1, *hexc(BG1))
    ctx.set_source(g)
    ctx.paint()


def echoes(path, n=4):
    """(t, position, angle, size) of the T echoes, spaced by arc length along the path."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
    out = []
    for k in range(n):
        u = 0.14 + 0.58 * k / (n - 1)
        i = int(np.searchsorted(cum, u))
        out.append((u, path[min(i, len(path) - 1)], -75 * (1 - u) ** 1.1, 226 * (0.5 + 0.35 * u)))
    return out


def art_bbox(Pc=P_HERO):
    """Bounding box (x0, y0, x1, y1) of the curve + T goal outline, in art coordinates."""
    gx, gy = GOAL
    path = bez(*[np.array(p, float) for p in Pc], np.linspace(0, 1, 400))
    goal = np.array(t_points(gx, gy, 250, 0, pivot="com"))
    ech = [np.array(t_points(p[0], p[1], sz, ang, pivot="com")) for _, p, ang, sz in echoes(path)]
    allp = np.concatenate([path, goal] + ech)
    m = 14  # glow / stroke margin
    return allp[:, 0].min() - m, allp[:, 1].min() - m, allp[:, 0].max() + m, allp[:, 1].max() + m


def art(ctx, Pc=P_CONCEPT):
    gx, gy = GOAL
    # faint concentric arcs (field lines) radiating from the goal
    for k in range(1, 14):
        ctx.arc(gx, gy, 60 + k * 46, 0, 2 * math.pi)
        rgb(ctx, "#2A3557", 0.55 * (1 - k / 15))
        ctx.set_line_width(1.2)
        ctx.stroke()
    P = [np.array(p, float) for p in Pc]
    ts = np.linspace(0, 1, 400)
    path = bez(*P, ts)
    # trajectory ribbon: wide soft glow + crisp core, blue -> green
    for lw, a in [(46, 0.06), (26, 0.10), (12, 0.25), (4, 0.95)]:
        for i in range(len(path) - 1):
            t = i / (len(path) - 1)
            c = np.array(hexc(BLUE)[:3]) * (1 - t) + np.array(hexc(GREEN)[:3]) * t
            ctx.move_to(*path[i])
            ctx.line_to(*path[i + 1])
            ctx.set_source_rgba(*c, a * (0.2 + 0.8 * t))
            ctx.set_line_width(lw * (0.4 + 0.6 * t))
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            ctx.stroke()
    # echoes of the T along the curve (by arc length), rotating into place
    n = 4
    for k, (t, p, ang, size) in enumerate(echoes(path, n)):
        a = 0.05 + 0.18 * (k / n)
        t_path(ctx, p[0], p[1], size, ang, radius=4, pivot="com")
        c = np.array(hexc(BLUE)[:3]) * (1 - t) + np.array(hexc(SLATE)[:3]) * t
        ctx.set_source_rgba(*c, a)
        ctx.fill_preserve()
        ctx.set_source_rgba(*c, 0.25 + 0.45 * k / n)
        ctx.set_line_width(2)
        ctx.stroke()
    # goal outline (green) and the arrived T
    t_path(ctx, gx, gy, 250, 0, radius=4, pivot="com")
    ctx.save()
    rgb(ctx, GREEN, 0.18)
    ctx.set_line_width(26)
    ctx.stroke_preserve()
    rgb(ctx, GREEN)
    ctx.set_line_width(4)
    ctx.stroke()
    ctx.restore()
    t_path(ctx, gx, gy, 226, 0, radius=4, pivot="com")
    tg = cairo.LinearGradient(0, gy - 100, 0, gy + 140)
    tg.add_color_stop_rgba(0, *hexc("#E6ECF3"))
    tg.add_color_stop_rgba(1, *hexc("#8A9AAE"))
    ctx.set_source(tg)
    ctx.fill()
    # pusher at the end of the push, tucked under the bar
    ctx.arc(gx - 50, gy + 4, 21, 0, 2 * math.pi)
    rgb(ctx, BLUE)
    ctx.fill_preserve()
    rgb(ctx, "#A9BCF7")
    ctx.set_line_width(2)
    ctx.stroke()


def draw(ctx, w=W, h=H, with_text=True):
    background(ctx, w, h)
    art(ctx, P_CONCEPT)
    if with_text:
        tx = 940
        text(ctx, "JEPA", "Nimbus Sans Bold 118", tx, 262, "#F1F4F8", spacing=3, anchor="lB")
        text(ctx, "DOJO", "Nimbus Sans Bold 118", tx, 398, GREEN, spacing=3, anchor="lB")
        text(ctx, "learn the world. plan. arrive.", "IBM Plex Mono Medium 24", tx + 6, 432, "#8EA0B4", spacing=1, anchor="lt")


HERO_FONT = "Ubuntu Medium 128"   # the concept-6 (hanko seal) wordmark font
HERO_ART_H = 390                  # rendered height of the art group (px)
HERO_GAP = 90                     # gap between art and title (px)
HERO_PITCH = 140                  # baseline-to-baseline distance of the two title lines (px)
HERO_SHIFT = -105                    # optical correction (px, + = right): the faint tail weighs less than the solid T and title


def draw_hero(ctx, w=W, h=H):
    """Push-T Pro hero: art group + two-line title, centred together in the frame."""
    background(ctx, w, h)
    x0, y0, x1, y1 = art_bbox(P_HERO)
    k = HERO_ART_H / (y1 - y0)
    aw = (x1 - x0) * k
    tw = max(text_size(ctx, s_, HERO_FONT)[0] for s_ in ("Push-T", "Pro"))
    left = (w - (aw + HERO_GAP + tw)) / 2 + HERO_SHIFT
    ctx.save()
    ctx.translate(left, h / 2 - HERO_ART_H / 2)
    ctx.scale(k, k)
    ctx.translate(-x0, -y0)
    art(ctx, P_HERO)
    ctx.restore()
    tx = left + aw + HERO_GAP
    caph = text_size(ctx, "P", HERO_FONT)[1]
    base1 = h / 2 - (HERO_PITCH + caph) / 2 + caph   # block of two cap-height lines centred on h/2
    text(ctx, "Push-T", HERO_FONT, tx, base1, "#F1F4F8", anchor="lB")
    text(ctx, "Pro", HERO_FONT, tx, base1 + HERO_PITCH, GREEN, anchor="lB")


if __name__ == "__main__":
    s, c = new()
    draw(c)
    save(s, "c7_trail.png")
