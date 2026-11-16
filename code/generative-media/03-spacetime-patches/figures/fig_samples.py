"""Image data: 8 frames of a held-out clip, and of one sample each of the joint pixel model, the
latent model on the scaled autoencoder latent, and the latent model on the latent times 10 (s08)."""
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


m = load("s08_latent_diffusion")
torch = m.torch
CLIP = 3  # the same index in each set of 64, as in chapter 2's strip
pixel = m.spacetime.denoiser("joint")
pixel.load_state_dict(m.trained(m.__file__, "joint")["state"])
rows = [m.DATA[CLIP], m.videogen.sample(pixel.eval(), 64, seed=1)[CLIP]]
for name, source in (("latent_ae", "ae2"), ("latent_x10", "ae2")):
    model, scale = m.latent_model(name)
    vae = m.autoencoder(source)
    with torch.no_grad():
        z = m.ode_sample(model, (64, 4, 4, 4, 4), torch.Generator().manual_seed(1), 20)
        rows.append(vae.decode(z / scale).clamp(-1, 1)[CLIP])
GAP, S = 2, 16
width, height = 8 * S + 7 * GAP, len(rows) * S + (len(rows) - 1) * GAP
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "samples.csv", "w", encoding="utf8") as f:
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
