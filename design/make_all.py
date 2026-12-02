"""Render both README heroes into out/ (or $DESIGN_OUT) and copy them into ../assets/."""
import shutil
import subprocess
import sys

from lib import HERE, OUT

for script, png, asset in [("hero_jepa_dojo.py", "hero_jepa_dojo.png", "hero.png"),
                           ("hero_pusht_pro.py", "hero_pusht_pro.png", "pusht_pro_hero.png")]:
    subprocess.run([sys.executable, script], check=True, cwd=HERE)
    shutil.copy(f"{OUT}/{png}", f"{HERE}/../assets/{asset}")
    print(f"assets/{asset}")
