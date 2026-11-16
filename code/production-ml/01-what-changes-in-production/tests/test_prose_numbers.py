"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/01-what-changes-in-production.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/01-what-changes-in-production"

CLAIMS = [
    ("267\\,327 orders, 1.92\\,\\% of them fraud", "s01_world", "267,327 orders over 365 days"),
    ("267\\,327 orders, 1.92\\,\\% of them fraud", "s01_world", "fraud 1.92%"),
    ("more than 15.9 days to arrive, and one in ten more than 34.8", "s01_world", "median 15.9  p90 34.8"),
    ("8.3\\,\\% of frauds are never charged back, and 487 good orders are", "s01_world",
     "fraud never charged back 8.3%; chargebacks on good orders 487"),
    ("AUC 0.924 and average precision 0.660, on 53\\,238", "s02_notebook", "AUC 0.924  average precision 0.660"),
    ("AUC 0.924 and average precision 0.660, on 53\\,238", "s02_notebook", "test 53,238 orders"),
    ("AUC 0.870 and average precision 0.510", "s03_time_split", "AUC 0.870  average precision 0.510"),
    ("the row split scores 0.902, the card split 0.853 and the time split 0.870", "s04_why_lower",
     "random rows   AUC 0.902"),
    ("the row split scores 0.902, the card split 0.853 and the time split 0.870", "s04_why_lower",
     "random cards  AUC 0.853"),
    ("In the row split 88\\,\\% of the test frauds", "s04_why_lower", "(314 frauds); 88% on a card seen"),
    ("Its test set has 299 frauds, against 1\\,546", "s04_why_lower", "(299 frauds)"),
    ("Its test set has 299 frauds, against 1\\,546", "s04_why_lower", "(1,546 frauds)"),
    ("The time split also leaves 41\\,\\%", "s04_why_lower", "(1,546 frauds); 41% on a card seen"),
    ("recall 73.4\\,\\%, precision 88.0\\,\\%", "s05_threshold", "recall 73.4%, precision 88.0%"),
    ("it blocks 14.9\\,\\% of orders, and 8.5\\,\\%", "s05_threshold", "block 14.9% of orders, recall 68.9%, precision 8.5%"),
    ("11\\,501 good ones in three months", "s05_threshold", "good orders blocked 11,501"),
    ("Blocking nothing costs \\$1\\,914 per 1\\,000 orders and the old rule \\$1\\,705", "s06_costs",
     "block nothing   blocks  0.00%  recall   0.0%  cost per 1,000 orders $   1,914"),
    ("Blocking nothing costs \\$1\\,914 per 1\\,000 orders and the old rule \\$1\\,705", "s06_costs",
     "old rule        blocks  1.86%  recall  20.2%  cost per 1,000 orders $   1,705"),
    ("The balanced model costs \\$3\\,880", "s06_costs", "balanced 0.5    blocks 14.94%"),
    ("The balanced model costs \\$3\\,880", "s06_costs", "$   3,880"),
    ("the model trained on real proportions costs \\$1\\,085, and \\$1\\,066", "s06_costs",
     "model at 0.5    blocks  0.86%  recall  41.8%  cost per 1,000 orders $   1,085"),
    ("the model trained on real proportions costs \\$1\\,085, and \\$1\\,066", "s06_costs",
     "model at 0.36   blocks  0.98%  recall  43.1%  cost per 1,000 orders $   1,066"),
    ("0.011~ms per order in a batch, 3.32~ms one at a time, 294 times", "s07_one_row",
     "one row at a time: 3.32 ms per order, 294 times the batch cost"),
    ("3.24~ms at the median and 5.65~ms at the 99th percentile, the numeric path 0.03 and 0.10~ms", "s08_budget",
     "pandas row  p50  3.24 ms  p99  5.65 ms"),
    ("3.24~ms at the median and 5.65~ms at the 99th percentile, the numeric path 0.03 and 0.10~ms", "s08_budget",
     "numpy row   p50  0.03 ms  p99  0.10 ms"),
    ("identical scores on 200 orders", "s08_budget", "on 200 orders: 0.0e+00"),
    ("raises a \\texttt{KeyError} naming \\texttt{card\\_age\\_days}", "s09_contract",
     "KeyError: \"['card_age_days'] not in index\""),
    ("Month~8 shows 92\\,\\%, and month~9, still under way, only 34\\,\\%", "s10_late_labels",
     "    8       2.12%         1.96%          92%"),
    ("Month~8 shows 92\\,\\%, and month~9, still under way, only 34\\,\\%", "s10_late_labels",
     "    9       2.18%         0.75%          34%"),
    ("Eight parts; the model is one line", "s11_system", "8 parts; the model is one line of 'training'"),
]
FIGCLAIMS = [
    ("still falls from 0.966 in January to 0.889 in December", "auc_month.csv", "1,0.9660,nan"),
    ("still falls from 0.966 in January to 0.889 in December", "auc_month.csv", "12,0.8886,0.8413"),
    ("it costs \\$22\\,912 at 0.02", "cost_threshold.csv", "0.02,3186.9,22911.6"),
    ("At 0.96 it costs \\$1\\,076", "cost_threshold.csv", "0.96,1240.0,1075.9"),
    ("its threshold costs \\$1\\,076", "cost_threshold.csv", "0.96,1240.0,1075.9"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "csv", "line"), FIGCLAIMS)
def test_figure_claim(phrase, csv, line):
    assert phrase in TEX, phrase
    assert line in (FIG / csv).read_text(encoding="utf8").splitlines(), line
