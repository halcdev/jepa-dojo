"""Push-T Pro hero (assets/pusht_pro_hero.png): concept 7, trajectory, retitled. Writes out/hero_pusht_pro.png."""
from lib import *
import c7_trail

if __name__ == "__main__":
    s, c = new()
    c7_trail.draw_hero(c)
    save(s, "hero_pusht_pro.png")
