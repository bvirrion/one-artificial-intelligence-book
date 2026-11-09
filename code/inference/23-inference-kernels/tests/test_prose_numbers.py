"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output. The
measured steps are checked for the claims the prose makes of them, in the words it uses, so that a recapture that
contradicts the text fails here."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/23-inference-kernels.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/23-inference-kernels"

CLAIMS = [
    ("from 17.0542316 to 17.0542526", "s02_flags", "-O2                                     "),
    ("from 17.0542316 to 17.0542526", "s04_order", "left to right  17.0542316"),
    ("give the digits of the reordered build, 17.0542526", "s04_order", "8 lanes        17.0542526"),
    ("The float64 sum is 17.0542475", "s04_order", "float64        17.0542475"),
    ("the shell reports exit status $128 + 4 = 132$", "s06_sigill", "exit status 132: signal 4, SIGILL"),
    ("not one differs", "s11_gelu", "0 of 15 continuations changed"),
    ("Two of 120 continuations change", "s12_margin", "2 of 120 continuations changed"),
    ("at tokens 71 and 26", "s12_margin", "prompt  11: first change at token 71"),
    ("at tokens 71 and 26", "s12_margin", "prompt  35: first change at token 26"),
    ("moves a logit by up to 0.008", "s12_margin", "largest logit change 0.00836"),
    ("is 0.010 apart", "s12_margin", "smallest gap between the top two 0.00986"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def rows(stem):
    return (OUT / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]


def test_measured_claims():
    share = {r[:22].strip(): float(r.split()[-1].rstrip("%")) for r in rows("s01_where")[1:-1]}
    matrices = sum(v for k, v in share.items() if k not in ("layer norms", "GELU", "attention and the rest"))
    assert 80 < matrices < 95 and "about nine tenths of the token" in TEX
    assert share["GELU"] < 2 and share["feed-forward in"] + share["feed-forward out"] > 50
    ns = [float(r.split("ns a call")[0].split()[-1]) for r in rows("s02_flags")]
    assert max(ns[:3]) / min(ns[:3]) < 1.15 and 3.5 < ns[0] / ns[3] < 6 and "four to five times faster" in TEX
    assert [r.endswith("vectorised: yes") for r in rows("s02_flags")] == [False, True, True, True, True]
    unused, kept = (float(r.split(":")[1].split()[0]) for r in rows("s03_deleted"))
    assert unused < 1 < kept
    plain, eight, avx2 = (float(r[10:].split()[0]) for r in rows("s05_intrinsics"))
    assert avx2 < plain / 3 and avx2 < 1.2 * ns[3] and eight < plain
    token, head = (float(r.split()[1]) for r in rows("s08_layout"))
    assert token > 2 * head and "more than twice as fast" in TEX
    batch = [r.split(":")[1].split() for r in rows("s09_batch")]
    passes, vectors = [float(b[0]) for b in batch], [float(b[4]) for b in batch]
    assert 2.5 < passes[3] / passes[0] < 3.5 and "a batch of 8 costs about three times one vector" in TEX
    assert vectors == sorted(vectors, reverse=True) and vectors[3] - vectors[4] < 0.15 * vectors[3]
    assert 16 < float(batch[0][8]) < 20 and "about 18\\,GB/s on one core" in TEX
    threads = [r.split() for r in rows("s10_threads")]
    assert float(threads[1][2]) < 0.65 * float(threads[0][2]) and 32 < float(threads[2][6]) < 38
    assert "four reach about 35\\,GB/s" in TEX


def test_figure_data():
    share = list(csv.DictReader((FIG / "measured_share.csv").open()))
    assert len(share) == 8 and 95 < sum(float(r["share"]) for r in share) < 105
    flags = {r["flags"]: float(r["ns"]) for r in csv.DictReader((FIG / "measured_flags.csv").open())}
    assert list(flags) == ["O2", "O3", "haswell", "assoc", "fastmath", "avx2"] and flags["avx2"] < flags["O2"] / 3
    batch = [float(r["ms"]) for r in csv.DictReader((FIG / "measured_batch.csv").open())]
    threads = [float(r["ms"]) for r in csv.DictReader((FIG / "measured_threads.csv").open())]
    assert len(batch) == 5 and len(threads) == 3 and batch == sorted(batch, reverse=True)
