"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("64 samples 0.1016\\,m apart; density 40 at 7 samples from 3.488 to 4.098\\,m", "s01_ray",
     "every 0.1016 m density 40 at samples 3.488 to 4.098 m (7 samples)"),
    ("the ray caster finds the sphere at 3.415\\,m", "s01_ray", "the ray caster: first surface at 3.415 m"),
    ("At the first sample inside, alpha 0.983 and weight 0.983; then 0.017", "s02_composite",
     "sample 24: t 3.488 alpha 0.983 transmittance 1.000 weight 0.983 sample 25: t 3.590 alpha 0.983 transmittance 0.017 weight 0.017"),
    ("expected depth 3.490\\,m against 3.415", "s02_composite", "expected depth 3.490 m; the ray caster 3.415 m"),
    ("on 60\\,000 random rays the weights sum to between 0.0206 and 1.0000", "s03_checks", "weights sum from 0.0206 to 1.0000"),
    ("Both see a sphere at the same 114 pixels; depth error median 0.032\\,m, largest 0.058\\,m, with samples 0.051\\,m apart",
     "s04_image", "pixels on a sphere: compositing 114, ray caster 114, both 114 depth on the spheres: error median 0.032 m, largest 0.058 m; samples 0.051 m apart"),
    ("Trained in 6.7 minutes on the laptop (one CPU thread); PSNR 18.3\\,dB on the training views and 18.2\\,dB on the held-out views",
     "s05_raw", "trained in 6.7 min training views: PSNR 18.3 dB held-out views: PSNR 18.2 dB"),
    ("17.4\\,dB at step 1\\,500 and 18.1\\,dB at step 3\\,500", "s05_raw", "step 1500: PSNR on the batch 17.5 dB, held-out 17.4 dB"),
    ("17.4\\,dB at step 1\\,500 and 18.1\\,dB at step 3\\,500", "s05_raw", "step 3500: PSNR on the batch 18.5 dB, held-out 18.1 dB"),
    ("Trained in 6.6 minutes on the laptop (one CPU thread); PSNR 26.1\\,dB on the training views and 24.9\\,dB on the held-out views",
     "s06_fourier", "trained in 6.6 min training views: PSNR 26.1 dB held-out views: PSNR 24.9 dB"),
    ("20.0\\,dB at step 1\\,500, 24.3\\,dB at step 3\\,500", "s06_fourier", "step 1500: PSNR on the batch 20.2 dB, held-out 20.0 dB"),
    ("20.0\\,dB at step 1\\,500, 24.3\\,dB at step 3\\,500", "s06_fourier", "step 3500: PSNR on the batch 23.8 dB, held-out 24.3 dB"),
    ("18.3 and 18.2\\,dB for $L = 0$; 25.0 and 24.6 for $L = 2$; 26.1 and 24.9 for $L = 6$; 22.8 and 22.3 for $L = 10$", "s07_frequencies",
     "L = 0: 3 inputs; PSNR training 18.3 dB, held-out 18.2 dB L = 2: 15 inputs; PSNR training 25.0 dB, held-out 24.6 dB "
     "L = 6: 39 inputs; PSNR training 26.1 dB, held-out 24.9 dB L = 10: 63 inputs; PSNR training 22.8 dB, held-out 22.3 dB"),
    ("frequency 1 is 17\\,\\% missing at step 100 and 0\\,\\% at step 5\\,000; frequency 8 is 88\\,\\%, 92\\,\\% and still 36\\,\\% missing",
     "s08_spectral", "raw x, step 100: missing, frequency 1 17%, frequency 8 88% raw x, step 1000: missing, frequency 1 1%, "
     "frequency 8 92% raw x, step 5000: missing, frequency 1 0%, frequency 8 36%"),
    ("With $L = 3$: frequency 8 is 12\\,\\% missing at step 100 and 0\\,\\% at step 1\\,000", "s08_spectral",
     "L = 3, step 100: missing, frequency 1 0%, frequency 8 12% L = 3, step 1000: missing, frequency 1 0%, frequency 8 0%"),
    ("46 of the 5\\,120 held-out pixels are highlights. Position only: PSNR 24.9\\,dB, 18.5\\,dB on the highlights. With the direction: 23.4\\,dB, and 18.8\\,dB",
     "s09_direction", "highlight pixels: 46 of 5120 position only: PSNR 24.9 dB; on the highlights 18.5 dB with direction: PSNR 23.4 dB; on the highlights 18.8 dB"),
    ("last batch 25.4\\,dB, held-out PSNR 24.9\\,dB rendered at 48 samples and 25.1\\,dB at 192", "s10_fixed",
     "stratified samples: last batch 25.4 dB; held-out PSNR 24.9 dB at 48 samples, 25.1 dB at 192"),
    ("last batch 26.8\\,dB, held-out 23.3\\,dB at 48 and 24.1\\,dB at 192", "s10_fixed",
     "fixed samples: last batch 26.8 dB; held-out PSNR 23.3 dB at 48 samples, 24.1 dB at 192"),
    ("48 stratified samples: held-out PSNR 24.9\\,dB, trained in 6.6 minutes on the laptop (one CPU thread). 24 + 24 hierarchical: 23.3\\,dB, trained in 9.7 minutes",
     "s11_hierarchical", "48 stratified: held-out PSNR 24.9 dB, trained in 6.6 min 24 + 24 hierarchical: held-out PSNR 23.3 dB, trained in 9.7 min"),
    ("Our convention: 114 of 1\\,024 pixels see a sphere", "s12_convention", "lab convention (+z forward): 114 of 1024 pixels see a sphere"),
    ("The graphics convention: 0 of 1\\,024, rays $156^\\circ$ from the true ones", "s12_convention",
     "graphics convention (-z forward): 0 of 1024 pixels see a sphere, rays 156 degrees from the true ones on average"),
]


def output(name):
    path = next(OUT.glob(f"{name}*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_derived_numbers():
    assert round(40 * 6.5 / 64, 1) == 4.1 and round(3.490 - 3.415, 3) == 0.075 and round(3.488 - 3.415, 3) == 0.073
    assert round(10 ** (-18.2 / 20), 3) == 0.123 and round(10 ** (-24.9 / 20), 3) == 0.057
    assert round(9.7 / 6.6 - 1, 2) == 0.47 and round(24.9 - 23.3, 1) == 1.6 and round(25.1 - 24.4, 1) == 0.7
    assert round(24.1 - 23.3, 1) == 0.8 and round(25.1 - 24.9, 1) == 0.2 and round(26.1 - 24.9, 1) == 1.2
    assert round(6.5 / 48, 4) == 0.1354 and 3 + 6 * 6 == 39
    sys.path.insert(0, str(HERE / "steps"))
    import nerf
    assert sum(p.numel() for p in nerf.Field(6).parameters()) == 63236
    for text in ("the root-mean-square error from 0.123 to 0.057", "$\\sigma\\delta = 4.1$", "1.6\\,dB lower, and 47\\,\\% slower",
                 "changes its held-out score by 0.8\\,dB, against 0.2\\,dB", "13.5\\,cm apart"):
        assert text in TEX, text


def test_figure_data():
    curves = table("curves.csv")
    assert curves[-1]["raw"] == "18.19" and curves[-1]["fourier"] == "24.92" and curves[2]["raw"] == "17.39"
    ray = table("ray.csv")
    weights = sorted(float(r["weight"]) for r in ray)[-2:]
    assert [round(w, 3) for w in weights] == [0.017, 0.983]
    assert "falls to 18\\,dB" not in TEX and "near 18\\,dB after step 1\\,500" in TEX
