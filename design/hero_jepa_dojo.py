"""JEPA Dojo repo hero (assets/hero.png): concept 1, great-wave T, hero variant. Writes out/hero_jepa_dojo.png (+ .svg)."""
from lib import *
import c1_wave

if __name__ == "__main__":
    s, c = new()
    c1_wave.draw(c, hero=True)
    save(s, "hero_jepa_dojo.png")
