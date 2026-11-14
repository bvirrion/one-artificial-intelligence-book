"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Every step reads a derived table, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Cohere's 17 postings titled", "s01_titles", "'Member of Technical Staff': 17 titles; firms ['Cohere']"),
    ("all 19 of its research postings under one department", "s01_titles",
     "Modeling / Modeling 18, Modeling / Sovereign AI 1"),
    ("11 of the 17 use the words of infrastructure most", "s02_text",
     "Member of Technical Staff by text: pre 1, post 4, eval 1, infra 11, safety 0"),
    ("82 of the 133 research postings", "s01_titles", "133 research postings"),
    ("57 of the 133 titles, 43\\,\\%, name no team", "s01_titles",
     "pretraining 8, post-training 34, evaluation 5, infrastructure 7, safety 22, none 57"),
    ("the text agrees on 58 of 76 postings, 76\\,\\%", "s02_text", "the text agrees on 58 of 76 (76%)"),
    ("Five of the eight pretraining titles", "s02_text",
     "pretraining                    3       0       0       5       0      8"),
    ("split by text into 32 post-training, 21 infrastructure and 4 evaluation", "s02_text",
     "none                           0      32       4      21       0     57"),
    ("8 pretraining, 66 post-training, 9 evaluation, 28 infrastructure and 22 safety", "s02_text",
     "the chapter's teams: pre 8, post 66, eval 9, infra 28, safety 22"),
    ("data pipelines in 75\\,\\% and accelerators in 50\\,\\%; ``pretraining'' itself in 12\\,\\%",
     "s03_teams", "pretraining           38%      12%      75%      50%       0%      25%"),
    ("Reinforcement learning is named in 62\\,\\% of their qualifications and language models in 58\\,\\%",
     "s03_teams", "machine learning 82%, reinforcement learning 62%, language models 58%, python 47%"),
    ("Agents are named in 56\\,\\% and evaluation itself in 44\\,\\%", "s03_teams",
     "language models 67%, machine learning 67%, agents 56%, evaluation 44%"),
    ("18\\,\\% of post-training postings name evals", "s03_teams",
     "post-training         62%      18%      11%       5%      18%       9%"),
    ("Of 522 qualification sentences, 57\\,\\%", "s04_books", "all                    522      57%"),
    ("from 77\\,\\% for pretraining", "s04_books", "pretraining             13      77%"),
    ("to 51\\,\\% for evaluation", "s04_books", "evaluation              47      51%"),
    ("Book~9 for post-training at 20\\,\\%", "s04_books", "B3 33%, B2 29%, B9 20%, B4 16%"),
    ("Book~8 for infrastructure at 16\\,\\%", "s04_books", "B3 40%, B2 27%, B5 18%, B8 16%"),
    ("Book~18 for safety at 25\\,\\%", "s04_books", "B18 25%, B3 22%, B2 21%, B17 16%"),
    ("Book~15 through pretraining's data pipelines", "s04_books", "B15 62%, B2 54%, B3 54%, B6 54%"),
    ("22\\,\\%, asks for software engineering", "s05_gaps",
     "all               225     2%     8%     6%     9%     4%    22%     7%     9%    14%    18%"),
    ("Only 9 of the uncovered sentences", "s05_gaps", "9 of them name a keyword mapped to no book"),
    ("whose postings optimise instead (75\\,\\%)", "s06_duties",
     "optimize             75%     39%     11%     61%     18%"),
    ("rarely runs experiments, 7\\,\\%", "s06_duties", "run experiments      50%     35%     33%      7%     27%"),
    ("debugs in 32\\,\\%", "s06_duties", "debug                25%     32%     11%      7%      0%"),
    ("Safety evaluates, 55\\,\\%, and deploys, 64\\,\\%", "s06_duties",
     "deploy                0%     29%      0%     36%     64%"),
    ("106 of the 133 titles name no level, and only 29 postings state a number of years", "s07_levels",
     "no level in the title: 106 of 133; years stated: 29 of 133, of which 5 or more: 23"),
    ("5 years or more in 23 of the 29", "s07_levels", "of which 5 or more: 23"),
    ("Three titles name an early-career post", "s07_levels",
     "all                         3            8           13            3          106"),
    ("publishing in at most 14\\,\\%", "s06_duties", "publish               0%      3%     11%      4%     14%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    s1 = (OUT / "s01_titles.txt").read_text(encoding="utf8")
    eng = sum(int(x) for x in re.findall(r"engineer\s+(\d+)", s1))
    assert eng == 82 and round(57 / 133, 2) == 0.43
    assert round(66 / 133, 2) == 0.50 and "half of all research hiring" in TEX
    s4 = (OUT / "s04_books.txt").read_text(encoding="utf8")
    assert "57%" in s4 and "the 43\\,\\% that no book covers" in TEX
    assert "13 of the 133 are ties and 27 are won by one word or none" in TEX
    s6 = (OUT / "s06_duties.txt").read_text(encoding="utf8")
    assert "build                38%     89%     89%     79%     91%" in s6 and "79\\,\\% to 91\\,\\%" in TEX
    assert "collaborate          75%     53%     67%     50%     68%" in s6
    for name in ("confusion", "lines"):
        assert (ROOT / "figdata/industry" / HERE.name / f"{name}.csv").exists()
