"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/24-planning-a-large-run.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Planned without the optimiser, 524.3 MB", "s03_memory", "optimiser None: planned 524.3 MB, cap 655.4 MB"),
    ("gives a cap of 655.4 MB with a quarter to spare", "s03_memory", "cap 655.4 MB"),
    ("and its optimiser step cannot allocate", "s03_memory",
     "update 1's backward pass, then the allocator: can't allocate memory"),
    ("Planned with AdamW's two moments, 984.6 MB: both updates fit", "s03_memory",
     "optimiser adamw: planned 984.6 MB, cap 1230.8 MB\n  both updates"),
    ("The job fails every 24.4 hours, 29.5 times in thirty days", "s05_failures",
     "the job fails every 24.4 hours: 29.5 failures in 30 days of updates"),
    ("Young's interval is 54 minutes", "s05_failures", "Young's interval sqrt(2 C M) = 3,248 s, 54 minutes"),
    ("the smallest overhead of the five, 4.53\\,\\%", "s05_failures", "       54 min      13.3        19.3     4.53%"),
    ("saving every 10 minutes costs 11.18\\,\\% and every 12 hours 34.04\\,\\%", "s05_failures",
     "       10 min      72.0         8.5    11.18%"),
    ("saving every 10 minutes costs 11.18\\,\\% and every 12 hours 34.04\\,\\%", "s05_failures",
     "      720 min       1.0       244.1    34.04%"),
    ("from 30 to 54 minutes the overhead moves from 5.16\\,\\% to 4.53\\,\\%", "s05_failures",
     "       30 min      24.0        13.2     5.16%"),
    ("spends 72 hours saving to protect 8.5 hours of work", "s05_failures", "72.0         8.5"),
    ("loses 244 hours, ten days, to failures", "s05_failures", "244.1"),
    ("The plan says 31.36 days and the draws agree, mean 31.35, P50 31.34, P90 31.56; 46\\,\\% of runs are later",
     "s06_finish", "planned 31.36 days; drawn: mean 31.35, P50 31.34, P90 31.56; later than the plan: 46%"),
    ("a rate known to 3\\,\\% moves the P90 to 32.59 days", "s06_finish",
     "the rate is known to 3 %            31.37  32.59   50%"),
    ("with machines that fail twice as often the mean is 32.17 days and all the runs are late", "s06_finish",
     "machines fail twice as often        32.17  32.47  100%"),
    ("with a 5-minute save 33.67", "s06_finish", "a save takes 5 minutes              33.67  33.89  100%"),
    ("Ten of the 256 merges keep their ids", "s07_tokeniser", "merges at the same id: 10 of 256"),
    ("The first loss is 6.274 against $\\ln 528 = 6.269$", "s07_tokeniser",
     "first loss 6.274 against ln 528 = 6.269: the check passes"),
    ("With the old one 100.0\\,\\% of the ids survive a decode and a re-encode; with the new one 2.5\\,\\%",
     "s07_tokeniser", "old tokeniser bab1293a2d47: 100.0% of ids survive decode and encode"),
    ("With the old one 100.0\\,\\% of the ids survive a decode and a re-encode; with the new one 2.5\\,\\%",
     "s07_tokeniser", "new tokeniser 3da2558ffec2: 2.5% of ids survive decode and encode"),
    ("``erver w v mar e reesly true'' where they said ``sentence which is either true''", "s07_tokeniser",
     "' sentence which is either true (T)"),
    ("``erver w v mar e reesly true'' where they said ``sentence which is either true''", "s07_tokeniser",
     "'erver w v mar e reesly true"),
    ("Our rules count 410 billion parameters and $3.79 \\times 10^{25}$ FLOPs", "s10_large",
     "parameters 410B by our rules; 6PD 3.79e+25 FLOPs"),
    ("The job fails every 3.09 hours and saves every 19 minutes", "s10_large",
     "the job fails every 3.09 hours; save every 19 min"),
    ("The updates take 66.95 days, saving 3.47, maintenance 0.40, failures 8.62", "s10_large",
     "updates            66.95 days"),
    ("The updates take 66.95 days, saving 3.47, maintenance 0.40, failures 8.62", "s10_large",
     "failures            8.62 days"),
    ("P50 78.85 days and P90 80.98, with the updates 84.9\\,\\% of the wall time", "s10_large",
     "P50 78.85, P90 80.98 days; updates over wall time 84.9%"),
    ("The P90 runs from 75.30 to 85.20 days over the published range of throughput", "s10_large",
     "TFLOP/s a GPU                380   85.20     430   75.30"),
    ("from 75.98 to 92.80 over saves of 10 to 300 seconds", "s10_large",
     "save, s                       10   75.98     300   92.80"),
    ("6.5 TB, which 81 GPUs of 80 GB could hold", "s10_large", "6.5 TB, 81 GPUs of 80 GB"),
    ("a restart of 3 minutes instead of 10 to 77.71", "s10_large", "restart, s                   180   77.71"),
    ("On this laptop: 42\\,197 tokens a second, so 145.6 seconds of updates", "s01_sheet",
     "rate 42,197 tokens a second, measured on 100 updates"),
    ("On this laptop: 42\\,197 tokens a second, so 145.6 seconds of updates", "s01_sheet",
     "updates                145.6  100.0%"),
    ("Memory is 19.06 MB, of which 16.32 MB are activations; a checkpoint is 2.06 MB", "s01_sheet",
     "activations 16.32 MB, total 19.06 MB"),
    ("42\\,937 tokens a second this time, 143.1 seconds of updates and 11.5 of overheads, 154.6 in all; the final "
     "scoring is 6.4 of them", "s02_overheads", "rate 42,937 tokens a second"),
    ("the final scoring is 6.4 of them", "s02_overheads", "final scoring            6.4    4.1%"),
    ("The final scoring is the largest overhead, 4.1\\,\\% of the plan", "s02_overheads", "6.4    4.1%"),
    ("all sixty together cost 2.0 seconds", "s02_overheads", "evaluation               2.0    1.3%"),
    ("the launch 1.4 seconds and the tokenising 1.6", "s02_overheads", "launch                   1.4    0.9%"),
    ("the launch 1.4 seconds and the tokenising 1.6", "s02_overheads", "tokenising               1.6    1.0%"),
    ("154.6 in all", "s02_overheads", "total                  154.6"),
    ("the run takes 153.2 seconds against a plan of 154.6, a ratio of 0.99", "s04_run",
     "total               154.6     153.2   0.99"),
    ("the loop 143.4 against 145.2", "s04_run", "loop                145.2     143.4   0.99"),
    ("the start-up 3.6 against 3.0, the final scoring 5.6 against 6.4", "s04_run",
     "start-up              3.0       3.6   1.19"),
    ("the start-up 3.6 against 3.0, the final scoring 5.6 against 6.4", "s04_run",
     "final scoring         6.4       5.6   0.88"),
    ("the start-up took 19\\,\\% longer than planned", "s04_run", "3.0       3.6   1.19"),
    ("The plan of the updates alone is 7\\,\\% short", "s04_run",
     "the plan of updates alone, 143.1 s, is 7% short of the run"),
    ("is 1.109 of its length at 500 updates and 1.027 at 3\\,000", "s04_run",
     "500 updates 1.109, 1,000 updates 1.092, 1,500 updates 1.076, 3,000 updates 1.027"),
    ("the second process dies writing the card with \\texttt{KeyError: 'val'}", "s08_rehearsal",
     "steps only: 60 updates, killed after [30]; exits [-9, 1], resumed at [], last error KeyError: 'val'"),
    ("evaluates six times, saves three checkpoints, resumes at 20 and 40 after kills at 30 and 50", "s08_rehearsal",
     "scaled: 60 updates, killed after [30, 50]; exits [-9, -9, 0], resumed at [20, 40], no error"),
    ("evaluates six times, saves three checkpoints", "s08_rehearsal",
     "evaluations logged 6, checkpoints 3, peak rate reached 100%, held-out loss 5.289"),
    ("Its held-out loss, 5.289, is worse than the other's, 4.623", "s08_rehearsal",
     "evaluations logged 0, checkpoints 0, peak rate reached 60%, held-out loss 4.623"),
    ("is a no-go, on its restart and its card", "s09_gate",
     "rehearsal with only its steps scaled: NO GO\n  restart: resumed at [], each kill's last checkpoint is at [0]\n"
     "  card: no card.md"),
    ("the scaled one is a go", "s09_gate", "scaled rehearsal: GO"),
    ("is a no-go, on the frozen tokeniser and the card", "s09_gate",
     "scaled rehearsal, tokeniser retrained since: NO GO\n  frozen: the tokenizer changed\n"
     "  card: the card is not the run's"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(984.6 - 524.3, 1) == 460.3 and round(524.3 * 1.25, 1) == 655.4
    assert round(31.56 - 31.35, 2) == 0.21 and round(244.1 / 24) == 10
    assert round((12 * 60 + 1) / 2 / 60 + 10 / 60, 1) == 6.2  # hours lost to each failure at a 12-hour interval
    assert round(math.sqrt(2 * 60 * 3.09 * 3600) / 60) == 19
    assert round(15.6e12 / (16384 * 400e12 / (6 * 405e9)) / 86400, 2) == 66.95
    assert round(54 * 24 * 16384 / 419) == 50_677  # one GPU's hours between failures, about 50,000
    assert round(154.6 - 143.1, 1) == 11.5 and round(11.5 / 154.6 * 100, 1) == 7.4 and round(6.4 / 154.6 * 100, 1) == 4.1
    assert round((42_937 - 42_197) / 42_197 * 100, 1) == 1.8 and round(153.2 - 143.1) == 10
    assert round(1 - 143.1 / 153.2, 2) == 0.07 and round((1 - 143.1 / 153.2) * 60) == 4  # the same share of two months
    assert round(abs(1 - 153.2 / 154.6) * 100, 1) == 0.9 and round(5.6 / 6.4, 3) == 0.875  # an eighth
    assert round(1 - 143.4 / 145.2, 3) == 0.012 and round(1.109 - 1, 3) == 0.109 and round(1.027 - 1, 3) == 0.027
    assert 6000 // 100 == 60 and 6000 // 500 == 12  # the run's evaluations and checkpoints


def test_the_chapter_has_no_placeholder():
    assert not re.search(r"QQ[A-Z0-9]", TEX)
