"""Shared drawing helpers for the JEPA Dojo hero concepts (pycairo + pango, system python3)."""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["FONTCONFIG_FILE"] = os.path.join(HERE, "fonts.conf")
OUT = os.environ.get("DESIGN_OUT", os.path.join(HERE, "out"))
os.makedirs(OUT, exist_ok=True)

import cairo  # noqa: E402
import gi  # noqa: E402
import numpy as np  # noqa: E402

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo  # noqa: E402

W, H = 1600, 640
_KEEP = []


def hexc(h, a=1.0):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)) + (a,)


def rgb(ctx, c, a=None):
    if isinstance(c, str):
        c = hexc(c)
    if a is not None:
        c = c[:3] + (a,)
    ctx.set_source_rgba(*c)


def new(w=W, h=H):
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    c = cairo.Context(s)
    c.set_antialias(cairo.ANTIALIAS_BEST)
    return s, c


def rrect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def card_clip(ctx, w=W, h=H, r=28):
    rrect(ctx, 0, 0, w, h, r)
    ctx.clip()


# ---------- the Push-T T (bar 120x30, stem 30x90), unit box 0..120 ----------
T_PTS = [(0, 0), (120, 0), (120, 30), (75, 30), (75, 120), (45, 120), (45, 30), (0, 30)]


def t_points(cx, cy, size, ang_deg=0.0, pivot="box"):
    """T polygon scaled so its 120-unit box is `size` px, centred at (cx,cy), rotated."""
    s = size / 120.0
    a = math.radians(ang_deg)
    ca, sa = math.cos(a), math.sin(a)
    # pivot: box centre (60,60) or centre of mass (60, 3600*15+2700*75)/6300 = 40.7
    py = 60.0 if pivot == "box" else (3600 * 15 + 2700 * 75) / 6300.0
    out = []
    for x, y in T_PTS:
        dx, dy = (x - 60) * s, (y - py) * s
        out.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
    return out


def poly(ctx, pts, close=True):
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    if close:
        ctx.close_path()


def t_path(ctx, cx, cy, size, ang=0.0, radius=0.0, pivot="box"):
    pts = t_points(cx, cy, size, ang, pivot)
    if radius <= 0:
        poly(ctx, pts)
        return
    # rounded corners: for each vertex, line to point before corner, arc-ish via curve_to
    n = len(pts)
    def lerp(p, q, t):
        return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
    first = True
    for i in range(n):
        p0, p1, p2 = pts[i - 1], pts[i], pts[(i + 1) % n]
        l1 = math.dist(p0, p1)
        l2 = math.dist(p1, p2)
        r = min(radius, l1 / 2, l2 / 2)
        a = lerp(p1, p0, r / l1)
        b = lerp(p1, p2, r / l2)
        if first:
            ctx.move_to(*a)
            first = False
        else:
            ctx.line_to(*a)
        k = 0.5523
        ctx.curve_to(*lerp(a, p1, k), *lerp(b, p1, k), *b)
    ctx.close_path()


# ---------- text ----------
_CHECKED = {}


def check_font(font):
    """Fail loud if Pango would silently substitute another family (e.g. a missing system font)."""
    if font in _CHECKED:
        return
    fm = PangoCairo.FontMap.get_default()
    want = Pango.FontDescription.from_string(font)
    got = fm.load_font(fm.create_context(), want).describe()
    fam_w, fam_g = want.get_family().lower(), got.get_family().lower()
    # Droid Sans Japanese resolves to the 'Droid Sans' family name, which is fine
    if not (fam_g == fam_w or fam_w.startswith(fam_g)):
        raise RuntimeError(f"font {font!r} resolved to {got.to_string()!r}; install it or fix fonts.conf")
    _CHECKED[font] = True


def layout(ctx, text, font, spacing=0.0, markup=False):
    check_font(font)
    lay = PangoCairo.create_layout(ctx)
    lay.set_font_description(Pango.FontDescription.from_string(font))
    if markup:
        lay.set_markup(text, -1)
    else:
        lay.set_text(text, -1)
    if spacing:
        attrs = Pango.AttrList()
        attrs.insert(Pango.attr_letter_spacing_new(int(spacing * Pango.SCALE)))
        lay.set_attributes(attrs)
    return lay


def ink_extents(lay):
    ink, logical = lay.get_pixel_extents()
    return ink, logical


def text(ctx, s, font, x, y, color="#000000", spacing=0.0, anchor="lt", path_only=False, use_ink=True):
    """Draw text. anchor: l/c/r + t/m/b/B(baseline) using ink box (tight)."""
    lay = layout(ctx, s, font, spacing)
    ink, logical = lay.get_pixel_extents()
    # trailing letter spacing inflates width; use ink box for alignment
    bx, by, bw, bh = (ink.x, ink.y, ink.width, ink.height) if use_ink else (logical.x, logical.y, logical.width, logical.height)
    h, v = anchor[0], anchor[1]
    ox = {"l": -bx, "c": -bx - bw / 2, "r": -bx - bw}[h]
    if v == "B":
        oy = -lay.get_baseline() / Pango.SCALE
    else:
        oy = {"t": -by, "m": -by - bh / 2, "b": -by - bh}[v]
    ctx.save()
    ctx.move_to(x + ox, y + oy)
    PangoCairo.layout_path(ctx, lay)
    if not path_only:
        rgb(ctx, color)
        ctx.fill()
    ctx.restore()
    return (x + ox + bx, y + oy + by, bw, bh)


def text_size(ctx, s, font, spacing=0.0):
    lay = layout(ctx, s, font, spacing)
    ink, _ = lay.get_pixel_extents()
    return ink.width, ink.height


# ---------- textures ----------
def noise_surface(w, h, seed=0, scale=1.0, alpha=0.06, color=(0, 0, 0), blur=0):
    rng = np.random.default_rng(seed)
    n = rng.random((h, w)).astype(np.float32)
    if blur:
        k = blur
        c = np.cumsum(np.cumsum(np.pad(n, ((k, k), (k, k)), mode="wrap"), 0), 1)
        n = (c[2 * k:, 2 * k:] - c[:-2 * k, 2 * k:] - c[2 * k:, :-2 * k] + c[:-2 * k, :-2 * k])[:h, :w]
        n = (n - n.min()) / (n.max() - n.min() + 1e-9)
    a = (n * alpha * 255).astype(np.uint8)
    arr = np.zeros((h, w, 4), np.uint8)
    # premultiplied BGRA
    arr[..., 0] = (a * color[2]).astype(np.uint8)
    arr[..., 1] = (a * color[1]).astype(np.uint8)
    arr[..., 2] = (a * color[0]).astype(np.uint8)
    arr[..., 3] = a
    surf = cairo.ImageSurface.create_for_data(memoryview(arr).cast("B"), cairo.FORMAT_ARGB32, w, h, w * 4)
    _KEEP.append(arr)
    return surf


def paper(ctx, w=W, h=H, seed=1, strength=1.0):
    """Fibrous paper grain: fine noise + soft blotches."""
    ctx.save()
    ctx.set_source_surface(noise_surface(w, h, seed, alpha=0.05 * strength), 0, 0)
    ctx.paint()
    ctx.set_source_surface(noise_surface(w, h, seed + 7, alpha=0.07 * strength, blur=18), 0, 0)
    ctx.paint()
    ctx.restore()


def vignette(ctx, w=W, h=H, strength=0.35, color=(0, 0, 0)):
    g = cairo.RadialGradient(w / 2, h / 2, min(w, h) * 0.3, w / 2, h / 2, max(w, h) * 0.75)
    g.add_color_stop_rgba(0, *color, 0)
    g.add_color_stop_rgba(1, *color, strength)
    ctx.set_source(g)
    ctx.paint()


# ---------- brush strokes ----------
def brush_stroke(ctx, pts, widths, color, seed=0, bristles=60, dry_from=0.75, alpha=1.0):
    """Sumi-style brush: a solid body polygon plus bristle streaks that break up near the end."""
    rng = np.random.default_rng(seed)
    pts = np.asarray(pts, float)
    widths = np.asarray(widths, float)
    d = np.gradient(pts, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    n = len(pts)
    t = np.linspace(0, 1, n)
    # body (slightly narrower than full width, fades before the dry end)
    body_w = widths * 0.82
    left = pts + nrm * body_w[:, None] / 2
    right = pts - nrm * body_w[:, None] / 2
    cut = int(n * (dry_from + 0.12))
    rgb(ctx, color, alpha)
    poly(ctx, list(map(tuple, left[:cut])) + list(map(tuple, right[:cut][::-1])))
    ctx.fill()
    # bristles
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for b in range(bristles):
        off = rng.uniform(-0.5, 0.5)
        bw = rng.uniform(0.6, 2.4) * widths.max() / 60
        # each bristle ends somewhere in the dry zone; edge bristles end earlier
        end = dry_from + (1 - dry_from) * rng.uniform(0.2, 1.0) * (1 - 0.6 * abs(off) * 2) ** 0.5
        end = min(end, 1.0)
        start = rng.uniform(0, 0.08)
        idx = np.where((t >= start) & (t <= end))[0]
        if len(idx) < 3:
            continue
        p = pts[idx] + nrm[idx] * (off * widths[idx])[:, None]
        # gaps in the dry zone
        segs = []
        cur = []
        for k, j in enumerate(idx):
            gap = t[j] > dry_from and rng.random() < 0.06
            if gap and cur:
                segs.append(cur)
                cur = []
            else:
                cur.append(p[k])
        if cur:
            segs.append(cur)
        rgb(ctx, color, alpha * rng.uniform(0.55, 1.0))
        ctx.set_line_width(bw)
        for sg in segs:
            if len(sg) < 2:
                continue
            ctx.move_to(*sg[0])
            for q in sg[1:]:
                ctx.line_to(*q)
            ctx.stroke()


def save(surf, name):
    path = os.path.join(OUT, name)
    surf.write_to_png(path)
    return path


def on_background(src_png, out_png, bg):
    """Composite a (possibly transparent-cornered) PNG on a flat background, side by side light/dark."""
    img = cairo.ImageSurface.create_from_png(src_png)
    w, h = img.get_width(), img.get_height()
    pad = 40
    s, c = new(w + 2 * pad, h + 2 * pad)
    rgb(c, bg)
    c.paint()
    c.set_source_surface(img, pad, pad)
    c.paint()
    s.write_to_png(out_png)
