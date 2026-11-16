from lab.genzoo import fashion_vae
from s02_first_stage import BETA, decode
from s04_unscaled import judge, line
from s05_scale import SCALE, scaled
from s06_symptom import unit  # chapter 18
from s08_fix import fixed  # chapter 18: the pixel model, 6,000 steps

if __name__ == "__main__":
    vae = fashion_vae(BETA)
    print(line("pixel, 6,000 steps", judge(unit(fixed()[1]))))
    for name, steps in (("latent-scaled", 6000), ("latent-scaled-long", 18000)):
        samples = scaled(name, steps)[1]["samples"]
        print(line(f"latent, {steps:,} steps", judge(decode(vae, samples / SCALE))))
