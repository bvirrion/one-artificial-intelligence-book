"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/01-anatomy-of-a-pretraining-run.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Of 4\\,279 records, 3\\,872 are HTML pages", "s02_fetch", "4279 records, 3872 HTML pages"),
    ("The crawl is 7.57 MB compressed and 13.76 MB", "s02_fetch", "7.57    13.76"),
    ("3\\,418 pages pass the filter, and 3\\,196 remain", "s05_dedup", "3196 pages after"),
    ("Twelve of the kept pages", "s07_decode", "12 of them hold"),
    ("3\\,625\\,935 tokens", "s07_decode", "3625935 tokens"),
    ("3\\,160\\,500 tokens to train on, 468\\,631 to validate", "s08_shards", "'tokens': 468631"),
    ("The first loss, 6.276, is $\\ln 528 = 6.269$", "s09_train", "before training 6.276, and ln n_v = 6.269"),
    ("The model scores 3.407 on the held-out sites and 3.483", "s10_evaluate", "held-out chapters   model 3.483"),
    ("The trigram table scores 3.042", "s10_evaluate", "trigram 3.042"),
    ("falls from 3.407 to 3.124", "s13_bug", "held-out sites      model 3.124"),
    ("rises from 3.483 to 3.605", "s13_bug", "held-out chapters   model 3.605"),
    ("Three lines in 119", "s14_found_late", "3 of 119 generated lines"),
    ("13.76 MB of HTML becomes 7.63 MB of text, then 6.60 MB", "s11_save", "7.06     6.60"),
    ("which take 7.25 MB", "s11_save", "6.60     7.25"),
    ("5.3 FLOPs per parameter per token", "s12_scale", "(5.3 P)"),
    ("2.09 compressed bytes per kept token", "s11_save", "2.09 compressed bytes per token"),
    ("2.9 TB of compressed crawl", "s12_scale", "2.9 TB compressed"),
    ("Our 42 GFLOP/s", "s12_scale", "41.98 GFLOP/s"),
    ("some 400 thousand years", "s12_scale", "413,334 years"),
    ("at least 44 seconds", "s15_cost", "52.83 s"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_shares_of_the_budget():
    rows = [line.split() for line in (OUT / "s11_save.txt").read_text(encoding="utf8").splitlines()]
    share = {r[0]: float(r[2].rstrip("%")) for r in rows if len(r) == 5 and r[2].endswith("%")}
    assert "training dominates. It took 84\\,\\% of the minute and evaluation took 13\\,\\%" in TEX
    assert round(share["train"]) == 84 and round(share["evaluate"]) == 13
    data = sum(share[k] for k in ("fetch", "extract", "filter", "dedup", "tokenise", "shard"))
    assert "the last 3\\,\\%" in TEX and round(data) == 3
