"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "19-latent-diffusion"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("the samples score a Frechet distance of 41.8", "s05_scale", "Frechet 41.828"),
    ("against the pixel model's 158.8", "s07_quality", "Frechet 158.793"),
    ("the latents carry 4\\,150 nats per image; at $\\beta = 0.01$ they carry 322", "s01_bits",
     "0.0       4149.6         0.0062       0.943"),
    ("they carry 322", "s01_bits", "0.01        322.4         0.0062       0.938"),
    ("at $\\beta = 4$, 11 nats per image, the reader agrees on 58\\,\\%", "s01_bits",
     "4.0         11.4         0.0414       0.576"),
    ("86\\,345 parameters", "s02_first_stage", "86345 parameters"),
    ("mean pixel 0.014 against 0.287", "s02_first_stage", "reader sure of 0.168, mean pixel 0.014"),
    ("mean pixel 0.014 against 0.287", "s02_first_stage", "reader sure of 0.737, mean pixel 0.287"),
    ("a standard deviation of 1.74, and their channels differ: from 2.57 to 0.80", "s03_latents",
     "all     -0.510  1.743"),
    ("from 2.57 to 0.80", "s03_latents", "2 -0.464  0.804"),
    ("a shift of $+1.11$ in log SNR", "s03_latents", "2 log std = +1.111"),
    ("computes it from 5\\,000 images, 0.5722; on all 60\\,000 latents it is 0.5738", "s03_latents",
     "0.5722; 1 / std of all: 0.5738"),
    ("One thousand test images score 5.7, 0.048 and 0.74", "s04_unscaled",
     "test images             : Frechet 5.740, class gap 0.048, sure 0.735"),
    ("its samples have the data's spread, 1.72 against 1.74", "s04_unscaled",
     "samples' std 1.723, data's 1.743"),
    ("whose spread is 4.39, scores 74.7", "s04_unscaled", "Frechet 74.691"),
    ("4.41 against 4.39", "s04_unscaled", "samples' std 4.407, data's 4.389"),
    ("from 74.7 to 51.7", "s09_kl_weight", "Frechet 51.739"),
    ("the gap is 5.0 and 4.3", "s05_scale", "6,000: unscaled minus scaled 5.00"),
    ("the gap is 5.0 and 4.3", "s05_scale", "8,000: unscaled minus scaled 4.28"),
    ("the samples have 0.974 of it", "s05_scale", "samples' std 0.974, data's 1.000"),
    ("2.05 billion operations for a batch of 32", "s06_cost", "2.05 GFLOP"),
    ("against 6.30 for the pixel U-Net: 3.1 times fewer", "s06_cost", "ratio: 3.1 in operations"),
    ("encoding and decoding 32 images is 0.72 billion operations", "s06_cost", "32 images: 0.717"),
    ("it improves to 24.3 and its sure share to 0.51", "s07_quality",
     "latent, 18,000 steps    : Frechet 24.298, class gap 0.073, sure 0.512"),
    ("with a class gap of 0.079 against 0.240", "s07_quality", "class gap 0.079"),
    ("a Frechet distance of 8.9 against 5.7, and the reader sure of 68\\,\\%", "s08_ceiling",
     "the same, rebuilt       : Frechet 8.949, class gap 0.051, sure 0.682"),
    ("at a squared error of 0.0061 per pixel", "s08_ceiling", "rebuilds: 0.0061 per pixel"),
    ("The first stage with no KL weight rebuilds best, 8.5", "s09_kl_weight", "Frechet 8.465"),
    ("the one at 0.01 rebuilds worst, 10.9, and gives the best, 39.4", "s09_kl_weight",
     "Frechet 10.871"),
    ("39.4", "s09_kl_weight", "Frechet 39.393"),
    ("a standard deviation of 4.39 overall", "s09_kl_weight", "latent std 4.389"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def rows(name):
    return list(csv.DictReader((FIG / name).open()))


def test_spread_caption():
    r = rows("spread.csv")
    assert [round(float(x["scaled_std"]), 2) for x in r] == [1.47, 0.65, 0.46, 0.79]
    assert "channel 0 at 1.47 and channel 2 at 0.46" in TEX


def test_compute_caption():
    pixel, latent = rows("compute_pixel.csv")[0], rows("compute_latent.csv")
    assert round(float(latent[0]["tflop"]) / float(pixel["tflop"]), 2) == 0.33
    assert round(float(latent[0]["frechet"]) / float(pixel["frechet"]), 2) == 0.26
    assert abs(float(latent[1]["tflop"]) / float(pixel["tflop"]) - 1) < 0.03
    assert latent[1]["frechet"] == "24.298"
