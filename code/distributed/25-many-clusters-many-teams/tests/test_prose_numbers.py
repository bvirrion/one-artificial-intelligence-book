"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
s05 and s06 are measured (MEASURED.txt): their timings are checked against the prose's rounded words with a tolerance,
their losses exactly."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


TEX = plain("parts/distributed/25-many-clusters-many-teams.tex")


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("East's mean wait is 4.7 hours, and one job in ten waits more than 11.8", "s01_two",
     "east: 600 jobs, mean wait   4.7 h, 90th percentile  11.8 h"),
    ("west's slots are busy 47 per cent of the time", "s01_two", "busy 47%"),
    ("east's jobs wait 4.7 hours on average, west's 0.1", "s01_two", "west: 600 jobs, mean wait   0.1 h"),
    ("from 2.4 hours to 0.4, by sending 233 jobs away from home", "s02_global", "two queues        mean wait   2.4 h"),
    ("from 2.4 hours to 0.4, by sending 233 jobs away from home", "s02_global",
     "one global queue  mean wait   0.4 h, 90th percentile   0.7 h, 233 jobs away"),
    ("the 90th percentile from 5.5 to 0.7", "s02_global", "90th percentile   5.5 h"),
    ("400 TB takes 3.7 days to copy at 10 Gb/s and costs \\$8\\,000", "s03_transfer",
     "400.0 TB:   88.9 h ( 3.7 days) to copy, $  8,000 in egress"),
    ("For 307 of the 1\\,200 jobs the copy takes longer than the run", "s03_transfer", "307 of 1200"),
    ("jobs finish 5.8 hours late on average against 4.0 for staying home", "s04_placement",
     "follow free slots wait  5.1 h, late  5.8 h"),
    ("jobs finish 5.8 hours late on average against 4.0 for staying home", "s04_placement",
     "stay              wait  4.0 h, late  4.0 h"),
    ("each seed bills \\$76\\,463 in egress on average, with 850 hours spent copying", "s04_placement",
     "copying   850 h, egress $ 76,463"),
    ("1.4 hours late, \\$3\\,926", "s04_placement", "follow the data   wait  1.4 h, late  1.4 h, copying    44 h, egress $  3,926"),
    ("the validation loss after 128 steps is 4.699 against 4.693", "s06_local", "every 8 steps :"),
    ("the validation loss after 128 steps is 4.699 against 4.693", "s06_local", "validation loss 4.699"),
    ("the validation loss after 128 steps is 4.699 against 4.693", "s06_local",
     "128 steps, no delay, every step synchronised: validation loss 4.693"),
    ("every 32 steps the step is nearly free and the loss 4.731", "s06_local", "validation loss 4.731"),
    ("sees its loss fall from 3.9554 to 3.8624", "s07_shared_lib", "chat   week 1 common 1.4: 3.9554   week 2 common 1.5: 3.8624"),
    ("its loss moves from 3.7978 to 3.7836", "s07_shared_lib", "code   week 1 common 1.4: 3.7978   week 2 common 1.5: 3.7836"),
    ("Only the search team, which pinned both libraries", "s07_shared_lib", "search week 1 common 1.4: 3.9942   week 2 common 1.4: 3.9942   same"),
    ("all three teams get week 1's numbers in week 2", "s08_pin", "chat   lock ['common==1.4', 'evalkit==2.0']: week 1 3.9554, week 2 from the lock 3.9554"),
    ("a withdrawn version is refused loudly", "s08_pin", "ValueError: no version of common"),
    ("All three fail", "s08_pin", "tests of ['search', 'chat', 'code'] fail"),
    ("73 per cent of its slice sits idle, while team b waits 32.1 hours on average with 3 per cent", "s09_quota",
     "hard quota, team a (32 slots): mean wait    0.2 h,  73% of its slice idle"),
    ("73 per cent of its slice sits idle, while team b waits 32.1 hours on average with 3 per cent", "s09_quota",
     "hard quota, team b (16 slots): mean wait   32.1 h,   3% of its slice idle"),
    ("One pool with no quotas gives everyone the same short wait, 0.6 hours", "s09_quota",
     "one pool, no quotas: mean wait a   0.6 h, b   0.6 h, c   0.6 h"),
    ("Team a waits 0.1 hours, b and c 0.8; the price is 125 stops and 105 slot-hours", "s09_quota",
     "quotas that lend   : mean wait a   0.1 h, b   0.8 h, c   0.8 h; busy 80%, 125 stops, 105 slot-hours lost"),
    ("Billed for use, team a pays \\$5\\,980; billed for the quota it holds, \\$22\\,196", "s10_chargeback",
     "team a: billed for use $    5,980, billed for its quota $   22,196"),
    ("team a keeps 16 slots, enough for its largest job, and b and c get 24 each", "s10_chargeback",
     "team a keeps 16 slots"),
    ("from 32.1 and 20.1 hours to 7.7 and 2.6", "s10_chargeback", "hard quota, team b (24 slots): mean wait    7.7 h"),
    ("from 32.1 and 20.1 hours to 7.7 and 2.6", "s10_chargeback", "hard quota, team c (24 slots): mean wait    2.6 h"),
    ("from 32.1 and 20.1 hours to 7.7 and 2.6", "s09_quota", "hard quota, team c (16 slots): mean wait   20.1 h"),
    ("its mean wait rises from 0.2 to 6.4 hours", "s10_chargeback", "hard quota, team a (16 slots): mean wait    6.4 h"),
    ("40 against 9.9", "s11_productivity", "many short runs        : 40.0 runs a week, 223.0 claimed, 3.0 confirmed"),
    ("3.0 against 5.2", "s11_productivity", "fewer, longer, repeated:  9.9 runs a week,  10.6 claimed, 5.2 confirmed"),
    ("on day 14.5 against 21.7", "s11_productivity", "the first on day 14.5"),
    ("on day 14.5 against 21.7", "s11_productivity", "the first on day 21.7"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_measured_steps_match_the_words():
    """s05: about 220 ms at 35 ms against about 10 with no delay; s06: about 30 ms every 8 steps."""
    s05 = out("s05_wan")
    at35 = float(re.search(r"delay 35 ms:\s+([\d.]+) ms", s05).group(1))
    base = float(re.search(r"the ([\d.]+) ms of no delay", s05).group(1))
    assert "a step takes about 220 milliseconds instead of about 10" in TEX
    assert 190 < at35 < 250 and 5 < base < 20 and at35 / base > 10
    every8 = float(re.search(r"every 8 steps :\s+([\d.]+) ms", out("s06_local")).group(1))
    assert "Every 8 steps, a step costs about 30 milliseconds instead of 220" in TEX and 20 < every8 < 45


def test_derived_numbers():
    assert "$6 \\times 35 = 210$ milliseconds" in TEX
    assert "a twentieth of the bill" in TEX and 15 < 76463 / 3926 < 25
    assert "almost four times its bill for use" in TEX and 3.5 < 22196 / 5980 < 4
    assert "for a loss 0.006 higher after 128 steps" in TEX and round(4.699 - 4.693, 3) == 0.006
