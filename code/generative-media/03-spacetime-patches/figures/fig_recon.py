"""Image data: 8 frames of a held-out clip and their reconstructions at temporal compression 2, 4
and 8 (the autoencoders of s09)."""
import contextlib
import importlib.util
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name


def load(step):
    spec = importlib.util.spec_from_file_location(step, HERE / "steps" / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


m = load("s09_time_halvings")
torch = m.torch
CLIP = 0
rows = [m.DATA[CLIP]]
for name in ("ae2", "ae4", "ae8"):
    model = m.autoencoder(name)
    with torch.no_grad():
        rows.append(model.decode(model.encode(m.DATA[CLIP:CLIP + 1])[0])[0].clamp(-1, 1))
GAP, S = 2, 16
width, height = 8 * S + 7 * GAP, len(rows) * S + (len(rows) - 1) * GAP
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "recon.csv", "w", encoding="utf8") as f:
    f.write("x,y,r,g,b\n")
    for y in range(height):
        r, py = divmod(y, S + GAP)
        for x in range(width):
            frame, px = divmod(x, S + GAP)
            if py >= S or px >= S:
                rgb = (1.0, 1.0, 1.0)
            else:
                rgb = ((rows[r][frame, :, py, px] + 1) / 2).clamp(0, 1).tolist()
            f.write(f"{x},{height - 1 - y}," + ",".join(f"{v:.3f}" for v in rgb) + "\n")
