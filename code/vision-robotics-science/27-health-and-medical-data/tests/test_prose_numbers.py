"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex")
                      .read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("predicts a condition with an AUC of 0.922 on held-out visits", "s02_internal",
     "held-out AUC 0.922 (95 % interval 0.901 to 0.939)"),
    ("0.897 when the held-out visits belong to patients the model never saw", "s06_patients",
     "split by patient: 0% of test visits share a patient with training; AUC 0.897"),
    ("0.890 at a third hospital", "s03_external", "site C: AUC 0.890 (95 % interval 0.868 to 0.912)"),
    ("rises to 0.951 while its score against illness falls to 0.600", "s05_process",
     "with the panel held out 0.942; site C: records 0.951, illness 0.600"),
    ("0.848 when it is scored against who was ill", "s05_process",
     "five features held out 0.922; site C: records 0.890, illness 0.848"),
    ("Site A tests 79\\,\\% of its visits, and records the condition at 11.2\\,\\% of them, "
     "against 11.8\\,\\% ill", "s01_records",
     "site A: 7,566 visits; ill 11.8%, tested 79.0%, recorded 11.2%; ill but untested 6%"),
    ("Site B tests 22.8\\,\\%, mostly those with high symptom scores, and 41\\,\\%",
     "s01_records", "site B: 7,493 visits; ill 6.6%, tested 22.8%, recorded 4.0%; ill but "
     "untested 41%"),
    ("and misses 46\\,\\%", "s01_records", "recorded 3.2%; ill but untested 46%"),
    ("At site C the AUC is 0.890, between 0.868 and 0.912", "s03_external",
     "site C: AUC 0.890 (95 % interval 0.868 to 0.912)"),
    ("predicts a mean risk of 0.058 where 0.032 is recorded", "s03_external",
     "site C: mean predicted risk 0.058, recorded rate 0.032"),
    ("0.234 against 0.126 in the riskiest", "s03_external",
     "fifth 5: predicted 0.234, recorded 0.126"),
    ("with an AUC of 1.000; without glucose, at 0.699", "s04_shortcut",
     "all five features: AUC 1.000 telling site A from B, without glucose: AUC 0.699"),
    ("are predicted a risk of 0.065 instead of 0.042", "s04_shortcut",
     "site B: recorded 0.040; predicted 0.042 as written, 0.065 with the other unit"),
    ("its visits are predicted 0.035, close to the recorded 0.032", "s04_shortcut",
     "site C: recorded 0.032; predicted 0.058 as written, 0.035 with the other unit"),
    ("0.848 against 0.890 at site C", "s05_process", "records 0.890, illness 0.848"),
    ("0.942 inside and 0.951 at site C", "s05_process", "held out 0.942; site C: records 0.951"),
    ("Split by visit, 86\\,\\% of the test visits", "s06_patients",
     "split by visit : 86% of test visits share a patient with training; AUC 0.922"),
    ("the AUC falls from 0.922 to 0.897", "s06_patients", "95 % interval 0.874 to 0.919"),
    ("at site A it predicts 0.098 against 0.092 recorded, at site B 0.039 against 0.044",
     "s07_temporal", "year 1, held out site B: AUC 0.937, predicted 0.039, recorded 0.044"),
    ("its recorded rate falls from 0.092 to 0.058, while the model still predicts 0.099",
     "s07_temporal", "year 2 site A: AUC 0.893, predicted 0.099, recorded 0.058"),
    ("from 0.853 to 0.893", "s07_temporal",
     "year 1, held out site A: AUC 0.853, predicted 0.098, recorded 0.092"),
    ("The cut at a risk of 0.072 finds 80\\,\\% of the recorded cases at sites A and B, with a "
     "specificity of 0.839 and a precision of 0.27", "s08_threshold",
     "A+B held out 0.069 0.80 0.839 0.27 20.5%"),
    ("At site C the specificity hardly moves, 0.831, and the sensitivity falls a little, to "
     "0.74, but the precision halves, to 0.13", "s08_threshold",
     "site C 0.032 0.74 0.831 0.13 18.8%"),
    ("brings the mean risk on the other visits from 0.053 to 0.038, against 0.031 recorded",
     "s08_threshold",
     "site C, other visits: predicted 0.053; recalibrated on 1,000: 0.038; recorded 0.031"),
    ("at 0.01 its net benefit is 0.0254 against 0.0215", "s09_decision",
     "0.01 0.0254 0.0215 0.0000"),
    ("at 0.05, 0.0153 against a negative $-0.0197$", "s09_decision",
     "0.05 0.0153 -0.0197 0.0000"),
    ("96\\,\\% of alerted visits were tested, against 19\\,\\%", "s10_feedback",
     "year 2: 12% alerted; tested 96% of alerted visits, 19% of the others"),
    ("scores 0.929 on held-out patients' year-2 records", "s10_feedback",
     "year 2 model 0.929 0.924 0.865"),
    ("0.865 against 0.859", "s10_feedback", "year 1 model 0.907 0.905 0.859"),
]


def output(step):
    return " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_and_arithmetic():
    auc = table("auc.csv")
    assert [round(float(r["auc"]), 3) for r in auc] == [0.922, 0.897, 0.887, 0.841]
    assert all(float(r["low"]) < float(r["auc"]) < float(r["high"]) for r in auc)
    rel = table("reliability_c.csv")
    assert len(rel) == 10 and all(float(r["recorded"]) < float(r["predicted"])
                                  for r in rel[5:])
    dec = table("decision.csv")
    assert all(float(r["model"]) > max(0.0, float(r["all"])) for r in dec)
    assert round(0.058 / 0.032, 1) == 1.8 and round(0.099 / 0.058, 1) == 1.7
    assert round(1 / 0.13) == 8 and round(0.0254 - 0.0215, 4) == 0.0039
    assert round(0.922 - 0.890, 3) == 0.032 and round(0.929 - 0.907, 3) == 0.022
