"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/classical-ml/{HERE.name}.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("falls from 0.44 to 0.21", "s03_explaining_away", "P(rain | wet, sprinkler) = 0.214"),
    ("raises the chance of rain from 0.200 to 0.439", "s02_enumerate", "P(rain) = 0.200; P(rain | wet) = 0.439"),
    ("Knowing that the sprinkler ran takes the rain from 0.439 to 0.214; a wet neighbour's lawn takes it to 0.926",
     "s03_explaining_away", "P(rain | wet, neighbour wet) = 0.926"),
    ("given the wet lawn the rain takes it from 0.679 to 0.331", "s03_explaining_away",
     "P(sprinkler | wet) = 0.679; P(sprinkler | wet, rain) = 0.331"),
    ("27\\,537 samples of 100\\,000 are kept, and the estimate is 0.2144 against 0.2140", "s04_sampling",
     "exact 0.2140, sampled 0.2144 from 27537"),
    ("217 are kept, and it is 0.3871 against 0.4444", "s04_sampling", "exact 0.4444, sampled 0.3871 from 217"),
    ("nearly a million at $n = 16$", "s05_elimination", "983040"),
    ("At $n = 30$ enumeration would need 31 billion", "s05_elimination", "31138512896"),
    ("in use for 34.9 percent of them, and shows 6 on 48.9 percent", "s06_casino",
     "0.349 of them loaded; sixes 0.275 overall, 0.489 on the loaded die"),
    ("$4.574772 \\times 10^{-10}$ both ways", "s07_forward", "forward 4.574772e-10, all 4096 paths 4.574772e-10"),
    ("every row after roll 437 is zero", "s08_scaled", "the last nonzero row is roll 437"),
    ("$\\log P(x) = -3\\,483.26$, and the probability of the loaded die at roll 2\\,000 is 0.283", "s08_scaled",
     "log P(x) = -3483.26; P(loaded at roll 2000 | rolls) = 0.283"),
    ("within $1.2 \\times 10^{-14}$", "s09_backward", "within 1.2e-14"),
    ("right for 81.5 percent of the rolls; using only the rolls so far, 77.4 percent", "s09_backward",
     "right for 0.815 of rolls; filtering alone: 0.774"),
    ("right for 80.3 percent of rolls", "s10_viterbi", "Viterbi path: right for 0.803"),
    ("switches dice 32 times, the per-roll choice 82 times, and the casino 142 times", "s10_viterbi",
     "switches: true 142, Viterbi 32, most probable state per roll 82"),
    ("uses a forbidden transition 26 times", "s11_forbidden", "forbidden transitions used 26"),
    ("0.655 against 0.614", "s11_forbidden", "Viterbi path: right for 0.614"),
    ("179 iterations, and the log-likelihood never fell", "s12_baum_welch", "179 iterations"),
    ("shows it with probability 0.581; it stays with probability 0.862", "s12_baum_welch", "[0.189, 0.581]"),
    ("stop after 3 iterations at $-8\\,770.11$", "s13_bad_starts", "3 iterations (limit 500), log-likelihood -8770.11"),
    ("creep for 500 iterations to $-8\\,763.56$", "s13_bad_starts", "500 iterations (limit 500), log-likelihood -8763.56"),
    ("$-8\\,703.89$ against $-8\\,709.22$", "s14_recovered", "log-likelihood: fitted -8703.89, true tables -8709.22"),
    ("Counting with the true states gives 0.496", "s14_recovered", "P(6 | loaded)          0.500        0.581          0.496"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
