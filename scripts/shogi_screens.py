"""Screenshots of the browser game for the paper: python scripts/shogi_screens.py FOLDER, after shogi_screens.js FOLDER 2."""
import json
import sys
from pathlib import Path

from PIL import Image

folder, out = Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "paper/figures"
SHOTS = ["02", "06", "14", "18", "30", "36", "42", "end"]


def save(name, to, width):
    im = Image.open(folder / f"{name}.png").convert("RGB")
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.quantize(128, dither=Image.Dither.NONE).save(out / f"{to}.png", optimize=True)


save("p2_10", "shogi_page", 1770)
for i, n in enumerate(SHOTS):
    save(f"g2_{n}", f"shogi_shot{i}", 620)
print(json.loads((folder / "g2.json").read_text())[-1]["moves"])
