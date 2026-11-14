"""The desktop of s01 as a PNG, three times its size, and its tree as rows of a table."""
from pathlib import Path

from lab.desktop import Desktop
from PIL import Image

HERE = Path(__file__).resolve().parents[1]

OUT = HERE.parents[2] / "figdata/agents" / HERE.name

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    d = Desktop(seed=1)
    image = d.render()
    image.resize((image.width * 3, image.height * 3), Image.Resampling.NEAREST).save(
        OUT / "desktop.png")
    rows = [rf"{n['id']} & {n['role']} & {n['name']} & ({', '.join(map(str, n['box']))})\\"
            for n in d.tree()]
    (OUT / "tree.tex").write_text("\n".join(rows) + "\n", encoding="utf8")
