"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/02-the-kv-cache.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("26\\,200 pairs without a cache against 460 with one: 57 times as many", "s01_waste", "16     100    26,200      460   57.0"),
    ("Agreement to about $2\\times10^{-5}$ over 4\\,096 positions", "s05_equal", "over 32 windows of 128: 1.9e-05: PASS"),
    ("a loss of 2.4901 nats per token", "s05_equal", "2.4901 nats per token"),
    ("The loss rises by only 0.003 nats", "s06_position_bug", "2.4932 nats per token"),
    ("fails by a factor of about $10^5$", "s06_position_bug", "7.1e+00: FAIL"),
    ("The mask of shape $(17, 17)$", "s07_mask_slice", "shape '[1, 1, 128]' is invalid for input of size 2176"),
    ("concatenation would copy 27~MB over 100 steps", "s09_preallocate", "concatenation would copy 26,828,800 bytes"),
    ("26 times less work than cropping", "s11_block_end", "tokens through the model per row:    639"),
    ("on these rows it is 0.02 lower", "s11_block_end", "re-prefill 96 when full  loss 2.5601"),
    ("doubles the loss to 5.05 nats", "s12_drop_oldest", "slide the cache          loss 5.0521"),
    ("4\\,096 bytes per token per sequence, half a megabyte per full block", "s13_memory",
     "per token per sequence: 4,096 bytes; one full block: 524,288"),
    ("64 sequences of 128 tokens need 32~MiB", "s13_memory", "formula 32.0 MiB"),
    ("in float16: 10~GiB for one sequence", "s13_memory", "10.0 GiB per sequence"),
    ("The same sentence as chapter~1's greedy run", "s04_model", "Sun, and the Sun's Sun's Sharpe ratio"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_crop_loss_is_the_higher_one():
    out = (OUT / "s11_block_end.txt").read_text()
    crop, chunk = (float(re.search(rf"{k}\s+loss (\d\.\d+)", out).group(1)) for k in ("crop every step", "when full"))
    assert round(crop - chunk, 2) == 0.02 and round(16_384 / 639) == 26


def test_the_sampler_matches_at_every_setting():
    assert (OUT / "s10_generate.txt").read_text().count("same tokens as lab.sampling.generate: True") == 3
