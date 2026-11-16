import sys

import s04_unscaled
from lab.genzoo import fashion_vae
from lab.images import load_fashion
from s02_first_stage import BETA, decode, latents
from s04_unscaled import judge, latent_model, line

SCALE = float(1 / latents().std())  # one number for every channel, as latent diffusion does


def scaled(name="latent-scaled", steps=6000):
    return latent_model(name, __file__, scale=SCALE, steps=steps)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    scaled(sys.argv[2], 18000 if sys.argv[2].endswith("long") else 6000)
elif __name__ == "__main__":
    _, saved = scaled()
    z, vae = saved["samples"], fashion_vae(BETA)
    data = latents() * SCALE
    print(f"scale {SCALE:.4f}: samples' std {z.std():.3f}, data's {data.std():.3f}")
    ours = decode(vae, z / SCALE)
    print(line("scaled latent model", judge(ours)))
    raw = decode(vae, latent_model("latent-raw", s04_unscaled.__file__)[1]["samples"])
    test = load_fashion()[2]
    for lo in (4000, 6000):  # two other sets of 2,000 reference images
        ref = test[lo:lo + 2000]
        gap = judge(raw, ref)["Frechet"] - judge(ours, ref)["Frechet"]
        print(f"against test images {lo:,} to {lo + 2000:,}: unscaled minus scaled {gap:.2f}")
