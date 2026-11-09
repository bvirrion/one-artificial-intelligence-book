"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/25-what-public-logbooks-teach.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("OPT: 96 events from the logbook, 2021-11-11 to 2022-01-06", "s01_table",
     "OPT: 96 events from OPT175B_Logbook.pdf, 2021-11-11 to 2022-01-06"),
    ("BLOOM: 19 from the chronicle, 2022-03-11 to 2022-07-04", "s01_table",
     "BLOOM: 19 events from chronicles.md, 2022-03-11 to 2022-07-04"),
    ("OPT's largest classes are hardware, 31, and instability, 20", "s01_table", "hardware             31      2"),
    ("OPT's largest classes are hardware, 31, and instability, 20", "s01_table", "instability          20      1"),
    ("BLOOM's are software, 8, and planned changes, 5", "s01_table", "software             14      8"),
    ("BLOOM's are software, 8, and planned changes, 5", "s01_table", "planned               8      5"),
    ("49 state an update and 5 the hours lost", "s01_table", "with an update: 49, with hours lost: 5"),
    ("The difference between 31 and 2 hardware rows", "s01_table", "hardware             31      2"),
    ("OPT's 56 days hold 41 failures; its busiest week, the third, has 23 events and its longest gap between "
     "failures is 6 days, from day 17", "s02_timeline",
     "41 failures; longest gap 6 days, from day 17; busiest week 3 with 23 events"),
    ("BLOOM's 115 days hold 2, 38 days apart, from day 10", "s02_timeline",
     "2 failures; longest gap 38 days, from day 10"),
    ("Its weeks hold 10, 12, 23 and 17 events, then 13, 6, 7, 6 and 2", "s02_timeline",
     "events a week 10 12 23 17 13 6 7 6 2"),
    ("its longest gap between recorded failures, 38 days", "s02_timeline", "longest gap 38 days"),
    ("OPT's logbook has 38 failure rows and 82 rows that act on the job; its notes say about 90 restarts", "s03_rate",
     "38 failures and 82 rows that act on the job in 56 days; the notes say about 90 restarts"),
    ("The table implies 35\\,085 GPU-hours between failures", "s03_rate",
     "our table: hardware and hang rows                  38             35,085"),
    ("the notes' two machines down a day 11\\,904", "s03_rate", "112             11,904"),
    ("OPT's paper 14\\,285", "s03_rate", "100             14,285"),
    ("BLOOM's paper 43\\,008 and the Llama~3 paper 50\\,677", "s03_rate", "1.5/wk             43,008"),
    ("BLOOM's paper 43\\,008 and the Llama~3 paper 50\\,677", "s03_rate", "419             50,677"),
    ("give OPT a failure every 35\\,085 GPU-hours", "s03_rate", "35,085"),
    ("which is 112 in the 56 days and a failure every 11\\,904 GPU-hours", "s03_rate", "112             11,904"),
    ("OPT states its hours lost once, 4.0 hours; BLOOM four times, 27.3 hours in all", "s04_cost",
     "OPT: 4.0 hours lost, stated in 1 of its rows"),
    ("OPT states its hours lost once, 4.0 hours; BLOOM four times, 27.3 hours in all", "s04_cost",
     "BLOOM: 27.3 hours lost, stated in 4 of its rows"),
    ("From 8 December to the end OPT advanced 88\\,802 updates in 29 days, 28.2 seconds an update against 19.9",
     "s04_cost", "OPT from 2021-12-08 to the end: 88,802 updates in 29 days, 28.2 s an update with every stop"),
    ("against 19.9 for its plan of 33 days", "s04_cost",
     "OPT planned: 33 days of compute for 143,052 updates, 19.9 s an update with none"),
    ("BLOOM advanced 82\\,072 in 108 days, 113.7 seconds against the 105 it timed", "s04_cost",
     "BLOOM from 2022-03-18 to 2022-07-04: 82,072 updates in 108 days, 113.7 s an update with every stop"),
    ("BLOOM advanced 82\\,072 in 108 days, 113.7 seconds against the 105 it timed", "s04_cost",
     "BLOOM planned on 2022-03-18: 105 s an update with no downtime"),
    ("OPT spent 28.2 seconds of wall time per update", "s04_cost", "28.2 s an update"),
    ("Hardware events led to 18 replaced machines and 11 restarts in OPT", "s05_actions",
     "  restart                11        4"),
    ("Hardware events led to 18 replaced machines and 11 restarts in OPT", "s05_actions",
     "  replace_node           18        3"),
    ("software events to 9 code fixes in OPT and 8 in BLOOM", "s05_actions",
     "  fix_code                0        0        0        0        9"),
    ("software events to 9 code fixes in OPT and 8 in BLOOM", "s05_actions",
     "  fix_code                0        0        0        1        8"),
    ("All 13 changes to the recipe are OPT's", "s05_actions", "changes to the recipe: 13, 13 of them in OPT's run"),
    ("The watch raises a norm spike at update 252 on seed 1 and 216 on seed 2", "s06_analogue",
     "seed 1: first alarm 'norm spike' at update 252"),
    ("The watch raises a norm spike at update 252 on seed 1 and 216 on seed 2", "s06_analogue",
     "seed 2: first alarm 'norm spike' at update 216"),
    ("Carried on, the run ends at 4.9936 and 4.9747", "s06_analogue", "  carry on                    4.9936"),
    ("Carried on, the run ends at 4.9936 and 4.9747", "s06_analogue", "  carry on                    4.9747"),
    ("The requeue from 200 ends at 4.9936 again", "s06_analogue", "  requeue from 200            4.9936"),
    ("halving at 600 ends at 4.9937 and 5.0272", "s06_analogue", "  halve at 600                4.9937"),
    ("halving at 600 ends at 4.9937 and 5.0272", "s06_analogue", "  halve at 600                5.0272"),
    ("Going back to 200 and halving ends at 4.7614 and 4.7411", "s06_analogue", "  back to 200, halve          4.7614"),
    ("Going back to 200 and halving ends at 4.7614 and 4.7411", "s06_analogue", "  back to 200, halve          4.7411"),
    ("going back and quartering at 3.8156 and 4.5227", "s06_analogue", "  back to 200, quarter        3.8156"),
    ("going back and quartering at 3.8156 and 4.5227", "s06_analogue", "  back to 200, quarter        4.5227"),
    ("half the peak throughout at 3.7356 and 4.6735", "s06_analogue", "  half the peak throughout    3.7356"),
    ("half the peak throughout at 3.7356 and 4.6735", "s06_analogue", "  half the peak throughout    4.6735"),
    ("the median loss has climbed from 4.61 to 5.19", "s06_analogue",
     "  carry on                    4.92  4.61  4.61  5.06  5.17  5.19"),
    ("it falls steadily to 3.84", "s06_analogue", "4.38  4.29  4.21  4.16  4.08  4.02  3.89  3.84"),
    ("OPT's sheet saves every 83 minutes, fails every 12 hours", "s07_planned",
     "a save every 83 min, a failure every 12 hours"),
    ("gives 33.0 days of updates, 0.4 of saves and 6.2 of failures: 39.6 days", "s07_planned",
     "updates 33.0, evaluation 0.0, checkpoints 0.4, failures 6.2 days; total 39.6 days"),
    ("16.4 short of the 56 the run took", "s07_planned", "the run took 56 days: 16.4 days on no line of the sheet"),
    ("11 infrastructure rows", "s07_planned", "infrastructure     11     2  none"),
    ("14 software rows; and the 20 rows of the instability", "s07_planned", "software           14     8  none"),
    ("14 software rows; and the 20 rows of the instability", "s07_planned", "instability        20     1  none"),
    ("OPT's rows state the update 38 times in 96 and the hours lost once; BLOOM's 11 in 19 and 4", "s08_missing",
     "the update reached     38/96    11/19"),
    ("OPT's rows state the update 38 times in 96 and the hours lost once; BLOOM's 11 in 19 and 4", "s08_missing",
     "the hours lost          1/96     4/19"),
    ("A cause is found in 87 of OPT's rows and all 19 of BLOOM's", "s08_missing", "a cause found          87/96    19/19"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(112 / 38, 2) == 2.95 and 992 * 24 * 56 // 112 == 11_904 and round(11_904 / 992) == 12  # three times
    assert round(11_904 / 8766, 2) == 1.36 and round(50_677 / 8766, 2) == 5.78  # one to six years of a GPU's time
    assert round(50_677 / 16_384, 2) == 3.09 and round(384 / 992, 2) == 0.39  # four tenths as many GPUs
    assert round(4.9936 - 4.7614, 2) == 0.23 and round(4.9747 - 4.7411, 2) == 0.23
    assert round(4.7614 - 4.7125, 2) == 0.05 and round(4.7920 - 4.7411, 2) == 0.05
    assert round(4.5227 - 3.8156, 1) == 0.7 and 600 - 252 == 348  # nearly 350 past the alarm
    assert round(0.128 * 253 / 500, 3) == 0.065 and round(0.064 * 500 / 500, 3) == 0.064  # the rates at the alarms
    assert round(0.128 / 0.008) == 16 and 1000 * 16 * 64 == 1_024_000
    assert round(16.4 / 39.6, 2) == 0.41 and 25 + 15 + 30 == 70 and round(250 * 33 * 86400 / 143052 / 60) == 83
    assert round(960.351 / 0.242) > 3 and round(0.947 / 0.242, 1) == 3.9 and 31219 - 31215 == 4  # BLOOM's spike
    assert round(231 * 3600 / 22000) == 38  # OPT's pace on 21 November


def test_the_chapter_names_no_individual_and_has_no_placeholder():
    assert not re.search(r"QQ[A-Z0-9]", TEX)
    assert "@" not in TEX
