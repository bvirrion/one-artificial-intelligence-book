"""Which earlier pixels the output at row 4, column 4 sees: plain against gated stacks."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s04_network import PixelCNN  # noqa: E402
from s07_test import dependencies  # noqa: E402
from s09_gated import GatedPixelCNN  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
CENTRE = 4 * 8 + 4


def status(deps):
    # 0 later, 1 seen, 2 earlier but unseen (the blind spot), 3 the pixel itself
    seen = deps[CENTRE]
    return [3 if j == CENTRE else 1 if seen[j] else 2 if j < CENTRE else 0 for j in range(64)]


plain, gated = status(dependencies(PixelCNN())), status(dependencies(GatedPixelCNN()))
OUT.mkdir(parents=True, exist_ok=True)
rows = ["x,y,plain,gated"] + [f"{j % 8},{j // 8},{plain[j]},{gated[j]}" for j in range(64)]
(OUT / "receptive.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
