# Design

The two README banners are drawn in code with pycairo and Pango.

| Script | Makes | Used as |
|---|---|---|
| `hero_jepa_dojo.py` | the T riding a great wave (`c1_wave.draw(hero=True)`) | `assets/hero.png` |
| `hero_pusht_pro.py` | the T sweeping into its goal, titled Push-T Pro (`c7_trail.draw_hero`) | `assets/pusht_pro_hero.png` |

To redraw both and copy them into `assets/`:

```bash
cd design && python3 make_all.py
```

It needs a Python with pycairo, PyGObject (Pango) and numpy. The JEPA Dojo title uses URW Gothic, a system font
from `urw-base35-fonts`; Ubuntu and IBM Plex Mono are bundled in `fonts/` with their licences. If a font is missing
the script stops instead of quietly using another one.
