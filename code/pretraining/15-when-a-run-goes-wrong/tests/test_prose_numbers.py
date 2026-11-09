"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/15-when-a-run-goes-wrong.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("the held-out loss falls from 4.270 at update 100 to 3.495 at 1\\,000", "s01_harness",
     "healthy: held-out 4.270 4.022 3.955 3.895 3.838 3.778 3.681 3.590 3.538 3.495"),
    ("the norm falls to 0.413 and climbs to 0.649", "s01_harness", "healthy: norm 0.53 0.449 0.421 0.413"),
    ("the norm falls to 0.413 and climbs to 0.649", "s01_harness", "0.614 0.649"),
    ("The poisoned updates' norms are 14.67, 15.27 and 14.14", "s02_poison", "norm 14.67, then 0.42"),
    ("The poisoned updates' norms are 14.67, 15.27 and 14.14", "s02_poison", "norm 15.27, then 0.44"),
    ("The poisoned updates' norms are 14.67, 15.27 and 14.14", "s02_poison", "norm 14.14, then 0.43"),
    ("5.437 at update 200, 4.537 at 400, and 3.365 at 600", "s02_poison", "update 600: loss 3.365, then"),
    ("5.437 at update 200, 4.537 at 400, and 3.365 at 600", "s02_poison", "update 200: loss 5.437, then 4.014"),
    ("The run ends 0.028 above the healthy one", "s02_poison", "3.620 3.567 3.523"),
    ("The training loss steps from 3.780 to 4.520 at update 600", "s03_shard",
     "training loss, mean of 501-600 3.780, of 601-700 4.520"),
    ("ends at 3.582, 0.087 above the healthy run's", "s03_shard", "3.625 3.582"),
    ("0.420 against 0.491 for updates 601 to 700", "s03_shard", "shard: norm 0.53 0.449 0.421 0.413 0.417 0.446 0.42"),
    ("0.420 against 0.491 for updates 601 to 700", "s01_harness", "0.446 0.491"),
    ("The loss climbs to 33.41 at update 143", "s04_lr", "highest training loss 33.41 at update 143"),
    ("The held-out loss ends at 5.315", "s04_lr", "5.316 5.315"),
    ("in the norm, 2.12 and then 6.86 where the healthy run has 0.53 and 0.45", "s04_lr", "typo: norm 2.12 6.86"),
    ("near 0.067 against 0.025", "s04_lr", "typo: ratio, block 0 0.0674"),
    ("near 0.067 against 0.025", "s01_harness", "healthy: ratio, block 0 0.0254"),
    ("all 668 losses from there to the end are NaN", "s05_nan_where", "non-finite losses from there to the end: 668 of 668"),
    ("The first empty window comes at update 333", "s05_nan_where", "first non-finite loss: update 333"),
    ("the token embedding, at update 334", "s05_nan_where", "first non-finite output of a module: update 334, module token"),
    ("With the guard on, 18 updates are skipped", "s06_guard", "guarded: 18 non-finite losses, 18 skipped"),
    ("The run ends at 3.509, 0.014 above", "s06_guard", "held-out at 1000: healthy 3.495, guarded 3.509"),
    ("the finite training losses 0.013 higher", "s06_guard", "mean of 901-1000: healthy 3.478, guarded 3.491"),
    ("The training loss is lowest at updates 501 to 550, 4.080, at a rate of 0.084", "s07_diverge",
     "training loss lowest at updates 501-550, 4.080, at a rate of 0.084"),
    ("the held-out loss at update 700, 4.110; both climb after, to 4.189 and 4.190", "s07_diverge",
     "held-out 4.110 at best, at update 700; 4.190 at the end"),
    ("from 0.028 to 0.047", "s07_diverge", "uncapped: ratio, block 0 0.034 0.0278"),
    ("from 0.0177 to 0.0021 in the first block", "s01_harness", "healthy: ratio, block 0 0.0254 0.0177"),
    ("The held-out loss is 3.858 at update 400 and at every evaluation after it", "s08_zero_lr",
     "zero_lr: held-out 4.266 3.997 3.888 3.858 3.858 3.858 3.858 3.858 3.858 3.858"),
    ("From update 401 the update ratios are exactly 0", "s08_zero_lr", "0.00105 0 0 0 0 0 0"),
    ("the norm stays near 0.45", "s08_zero_lr", "zero_lr: norm 0.529 0.455 0.448 0.451"),
    ("the held-out loss jumps to 9.105 and stays above 9", "s09_one_batch", "one_batch: held-out 4.270 4.022 3.955 9.105"),
    ("the training loss falls to 0.0019", "s09_one_batch", "0.00199 0.0019"),
    ("falls to 0.031 within a hundred updates", "s09_one_batch", "one_batch: loss 4.69 4.11 3.97 0.0311"),
    ("The held-out loss ends at 3.433, below the healthy run's 3.495", "s10_frozen", "3.472 3.433"),
    ("The second block's update ratio is 0 at every update", "s10_frozen", "frozen: ratio, block 1 0 0 0 0 0 0 0 0 0 0"),
    ("0.97 to 0.99 at every point", "s10_frozen", "frozen: norm 0.967 0.984 0.986 0.974 0.984 0.983 0.971 0.983 0.984 0.989"),
    ("Continuing ends at 3.582. Dropping the shard at update 800 ends at 3.553", "s12_rollback",
     "drop the shard at 800             3.675       3.553"),
    ("ends at 3.495, the healthy run", "s12_rollback", "roll back to 600, drop it         3.590       3.495        1200"),
    ("the uncapped warmup is caught at update 426. The five healthy seeds raise none", "s13_watch",
     "uncapped    norm spike 426; loss spike 428; held-out rising 1000"),
    ("the uncapped warmup is caught at update 426. The five healthy seeds raise none", "s13_watch",
     "healthy 5   no alarm"),
    ("the counters catch the guarded run at its first skip, update 333", "s13_watch",
     "guarded     loss not finite 333; norm not finite 333; update skipped 333"),
    ("the stall rule catches the zero rate at update 401", "s13_watch", "zero_lr     update stalled 401"),
    ("the stuck loader at update 366", "s13_watch", "one_batch   update stalled 366; held-out rising 400"),
    ("the loss rule alone catches the junk shard, on the update it enters", "s13_watch", "shard       loss spike 601"),
    ("the frozen block at the first update after the watch's warmup", "s13_watch", "frozen      update stalled 101"),
    ("The norm rule catches the poison, on the same update as the loss rule, and the typo first", "s13_watch", "typo        norm spike 101; loss spike 121"),
    ("The norm rule catches the poison, on the same update as the loss rule, and the typo first", "s13_watch", "poison      loss spike 200; norm spike 200"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), (step, printed)


def test_derived_numbers():
    assert round(14.67 / 0.42) == 35 and round(4.520 - 3.780, 2) == 0.74 and round(3.582 - 3.495, 3) == 0.087
    assert round(3.523 - 3.495, 3) == 0.028 and round(3.509 - 3.495, 3) == 0.014 and round(3.491 - 3.478, 3) == 0.013
    assert 1000 - 332 == 668 and round(4.190 - 4.110, 2) == 0.08 and round(4.190 - 3.495, 1) == 0.7
    assert round(0.0177 / 0.00209, 1) == 8.5 and round(3.553 - 3.495, 3) == 0.058 and 200 / 1000 == 0.2
    assert round(2.12 / 0.53) == 4 and round(8.49 / 0.421) == 20
