"""Exercise 5: pass the pixel model's samples through the first stage and score them again.
If the decoder's floor were what held the latent model back, the rebuilds would score like
the latent model."""
import _path  # noqa: F401
from lab.genzoo import fashion_vae
from s02_first_stage import BETA, decode, encode
from s04_unscaled import judge, line
from s06_symptom import unit
from s08_fix import fixed

vae, pixel = fashion_vae(BETA), unit(fixed()[1])
print(line("pixel samples", judge(pixel)))
print(line("the same, rebuilt", judge(decode(vae, encode(vae, pixel)))))
