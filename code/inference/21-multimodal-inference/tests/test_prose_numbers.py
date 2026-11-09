"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
The measured steps (s02, s03, s08) are checked for what does not depend on the machine only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/21-multimodal-inference.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/21-multimodal-inference"

CLAIMS = [
    ("A 224-pixel thumbnail at patch 16 is 196 tokens; a 1\\,344-pixel square is 7\\,056", "s01_image_tokens",
     "1344 x 1344     9,216     7,056"),
    ("it holds 3.45\\,GiB of cache", "s01_image_tokens", "3.45 GiB"),
    ("A screenshot of 1\\,920 by 1\\,080 at patch 28 is 2\\,691 tokens", "s01_image_tokens", "2,691 tokens"),
    ("The encoder has 2.8 million parameters", "s02_patch_encoder", "2,841,536 parameters"),
    ("The 896-pixel image is 3\\,136 positions", "s03_split", " 896 px     3,136"),
    ("one gap in a hundred is 320\\,ms", "s04_same_loop", "p99  320 ms"),
    ("falls from 190 to 116\\,ms", "s05_pool", "image TTFT p50  116 ms"),
    ("an image waits 12 seconds for its first token, and 53 wait more than ten", "s05_pool", "past 10 s 53"),
    ("A limit of 10 waiting images refuses 113 of the burst's", "s05_pool", "113 refused"),
    ("they find 81.5\\,\\% of requests", "s06_cache", "81.5%"),
    ("The 1\\,641 distinct images are a ceiling", "s06_cache", "1,641 distinct images"),
    ("91.8\\,\\% is exactly the share", "s06_cache", "91.8%"),
    ("differs from $b$'s own by up to 0.199", "s07_key", "largest gap 0.199"),
    ("The processing has a real-time factor of 0.54", "s09_jitter", "real-time factor 0.54"),
    ("3\\,970 frames of 30\\,000, 13\\,\\%, are not ready", "s09_jitter", "3,970"),
    ("Only 3.1\\,\\% of frames take longer than 20\\,ms", "s09_jitter", "3.1%"),
    ("cuts the misses to 1\\,111", "s09_jitter", "1,111"),
    ("to 102, a third of a percent", "s09_jitter", "102"),
    ("from 0.45 to 0.27", "s10_batching", "0.27"),
    ("an interruption wastes over a second of generator compute", "s11_barge_in", "160         1.07"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_measured_structure():
    """Counts, orders and verdicts, never the digits of a time."""
    rows = [line.split() for line in (OUT / "s02_patch_encoder.txt").read_text(encoding="utf8").splitlines()[2:]]
    ms = [float(r[-2]) for r in rows]
    assert [r[4] for r in rows] == ["196", "784", "1,764", "3,136"] and ms[-1] > 30 * ms[0]
    assert "over fifty times as long" in TEX and ms[-1] > 50 * ms[0]
    text = (OUT / "s03_split.txt").read_text(encoding="utf8").splitlines()
    assert text[-1].endswith("the engine answered: error")
    shares = [int(line.split()[-1].rstrip("%")) for line in text[2:-1]]
    assert all(30 <= s < 50 for s in shares) and "a third to almost half" in TEX
    clock = (OUT / "s08_audio_clock.txt").read_text(encoding="utf8").splitlines()[1:]
    late = [int(re.search(r"late +(\d+) of 500", line).group(1)) for line in clock]
    assert late[0] < 10 and late[1] > 125 and "more than a quarter are late" in TEX


def test_figure_data():
    tokens = list(csv.DictReader((FIG / "tokens.csv").open()))
    assert tokens[0]["p16"] == "196" and tokens[-1]["p16"] == "7056" and len(tokens) == 11
    buffer = list(csv.DictReader((FIG / "buffer.csv").open()))
    for col in ("s1", "s3", "s10"):
        values = [float(r[col]) for r in buffer]
        assert values == sorted(values, reverse=True)
    assert float(buffer[0]["s3"]) == pytest.approx(100 * 3970 / 30_000, abs=0.001)
    split = list(csv.DictReader((FIG / "measured_split.csv").open()))
    assert [r["side"] for r in split] == ["224", "448", "672"]
    assert all(float(r["prefill"]) > 5 for r in split)  # salted: not prefix-cache hits


def test_derived_numbers():
    assert round(2_841_536 / 942_848) == 3 and "three times BASE" in TEX
    mib = 784 * 4096 * 2 / 2**20
    assert round(mib) == 6 and round(500 * mib / 1024, 1) == 3.0 and "6\\,MiB an entry" in TEX
    assert round(1 - 1641 / 20_000, 3) == 0.918 and round(20_000 * 0.1 / 60) == 33
    assert 3136 + 20 + 64 > 2048 >= 1764 + 20 + 64
    assert 15_000 / 30_000 == 0.5 and 26_250 / 30_000 == 7 / 8 and "seven in eight at batch 8" in TEX
    assert round(102 / 30_000, 4) == 0.0034 and round(3970 / 30_000, 2) == 0.13
