"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/13-checkpoints-and-determinism.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("The resumed run ends 0.004 behind", "s01_naive", "straight run:  held-out 3.9061"),
    ("The resumed run ends 0.004 behind", "s01_naive", "resumed run:   held-out 3.9102"),
    ("4.08 at update 201 against 4.03", "s01_naive", "4.07   4.05   4.05   4.03   3.96   4.08"),
    ("a step of 1.52 where the straight run took 0.32", "s01_naive", "0.317  1.522  1.090  0.906  0.815  0.739"),
    ("a step of 1.52 where the straight run took 0.32", "s01_naive", "0.317  0.316  0.313"),
    ("the run ends 0.002 from the straight one", "s02_optimiser", "resumed run:   held-out 3.9082"),
    ("4.08, 4.04, 3.99 against 4.03, 4.05, 4.11", "s02_optimiser", "3.96   4.08   4.04   3.99   4.05   3.99"),
    ("Weights, optimiser and step are not enough: the restart test fails.", "s03_test", "after update 200: False"),
    ("the restart test passes wherever the run stops", "s04_generator", "after update 399: True"),
    ("the loss returns to 6.28", "s05_mutants", "model         FAIL               6.28            0.723"),
    ("the run ends 0.45 behind", "s05_mutants", "+0.4521"),
    ("0.122 at most against 0.316", "s05_mutants", "step          FAIL               4.03            0.122           600"),
    ("ends 0.097 better than the straight run", "s05_mutants", "-0.0966"),
    ("the held-out loss is 0.002 from the straight run", "s05_mutants", "generator     FAIL               4.08            0.309           400        +0.0021"),
    ("117 shards and 3.7 million tokens, of which the run reads 0.41 million", "s06_stream",
     "117 shards, 3,711,939 tokens; the run reads 409,600"),
    ("24\\,000 windows are trained on twice", "s07_cursor_lost", "cursor lost                    48,000     24,000       24,000                  63"),
    ("against 14 straight through", "s07_cursor_lost", "straight                       48,000     48,000            0                  14"),
    ("down to 752 windows, 1.3\\,\\% of the corpus, at 63 restarts", "s08_preempt", "63                48,000                   752               0.013"),
    ("costs 0.24 nats on the held-out text, from 0.13 on quantitative finance to 0.46 on mathematics", "s09_effect",
     "stream state kept                          3.6038       3.4373"),
    ("costs 0.24 nats on the held-out text, from 0.13 on quantitative finance to 0.46 on mathematics", "s09_effect",
     "stream state lost                          3.8452       3.8946"),
    ("the checkpoint of update 100 is still there and loads", "s10_atomic", "the checkpoint loads, update 100"),
    ("and a held-out loss 3 in the eighth decimal away", "s11_threads", "fingerprint 94831e17f0c6, held-out 4.28689377"),
    ("Two threads, for PyTorch and for the matrix library, give the same bits here too", "s11_threads",
     "2 threads, matrix library too  fingerprint 9b288156876f, held-out 4.28689380"),
    ("A checkpoint takes 12 bytes per parameter", "s12_cost", "12.0"),
    ("PyTorch reports 29 size mismatches", "s13_lab", "29 size mismatches"),
    ("it names \\texttt{d: 48 -> 64} here", "s13_lab", "another configuration: d: 48 -> 64"),
    ("whose shape is \\texttt{[528, 48]} in the file and \\texttt{[528, 64]} in the model", "s13_lab",
     "torch.Size([528, 48]) from checkpoint, the shape in current model is torch.Size([528, 64])"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), (step, printed)


def test_derived_numbers():
    assert round(3.9102 - 3.9061, 3) == 0.004 and round(3.9082 - 3.9061, 3) == 0.002 and round(1.522 / 0.316, 1) == 4.8
    assert round(0.815 / 0.297, 1) > 2 and 1600 / 57_885 < 0.03 and round(1600 / 57_885, 3) == 0.028
    kept = [3.4373, 3.4263, 3.9052, 3.4789, 3.5665, 3.4216]
    lost = [3.8946, 3.8325, 4.1654, 3.7945, 3.8608, 3.5543]
    gaps = [b - a for a, b in zip(kept, lost, strict=True)]
    assert round(min(gaps), 2) == 0.13 and round(max(gaps), 2) == 0.46 and round(3.8452 - 3.6038, 2) == 0.24
    assert 48_000 // 64 == 750 and round(48_000 / 752) == 64 and round(752 / 57_885, 3) == 0.013
    assert round(4.28689380 - 4.28689377, 8) == 3e-8 and 4 + 8 == 12
    assert "each piece of the job is 47 batches long" in TEX and 3000 // 64 == 46 and round(3000 / 64) == 47
