"""Every number in chapter 6's solutions, recomputed. The reference tests load the cached models (seconds each)."""
import subprocess
import sys
from pathlib import Path

import pytest

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"


def test_exercises_1_3_4():
    assert [round(sum(0.51**i for i in range(k + 1)), 4) for k in (1, 2, 4, 6)] == [1.51, 1.7701, 1.9704, 2.0225]
    assert round(0.4 + 1.2 + 0.3 - 1, 2) == 0.9 and round(1.53 / 1.4, 2) == 1.09
    assert round(0.51**4, 4) == 0.0677 and round(0.0677 / 1.9704, 3) == 0.034


def test_exercises_5_and_8():
    cost = {t: round(c + 0.4 * d, 2) for t, c, d in ((0, 0.43, 2.51), (0.3, 0.56, 1.38), (0.5, 0.57, 1.34),
                                                     (0.7, 0.60, 1.32), (0.9, 0.64, 1.27))}
    assert cost == {0: 1.43, 0.3: 1.11, 0.5: 1.11, 0.7: 1.13, 0.9: 1.15}
    assert round(5 / 4.8, 2) == 1.04 and 96 / 20 == 4.8


def test_problem_by_hand():
    probs = [0.3, 0.7 * 0.2, 0.7 * 0.8 * 0.2, 0.7 * 0.8 * 0.8 * 0.15, 0.7 * 0.8 * 0.8 * 0.85]
    assert round(sum(probs), 10) == 1 and round(sum((j + 1) * p for j, p in enumerate(probs)), 4) == 3.0888
    assert round(13.5 / 20, 2) == 0.68 and round((1 - 0.6**5) / 0.4, 4) == 2.3056


@pytest.mark.reference
@pytest.mark.parametrize("script,printed", [
    ("pb_budget.py", "best (6, 2.051962326869806)"),
    ("pb_budget.py", "5. constant 0.70 picks k = 4: predicted 1.795x, true 1.999x"),
    ("pb_budget.py", "7. flat verification: the best k is 0 from a draft call of 13.5 ms"),
    ("pb_budget.py", "8. the best k is 0 from bookkeeping of 43.3 ms per round"),
    ("pb_budget.py", "bookkeeping 0.0 calls: (1, 1.0066666666666666)"),
    ("pb_budget.py", "10. lookup: 1.7834 tokens per round, 21.94 ms per round, 1.626x"),
    ("pb_budget.py", "13. acceptance 0.1 lower: (4, 1.640453074433657)"),
    ("pb_budget.py", "14. new draft, 0.85 everywhere, 6 ms: (4, 1.5815058635394457)"),
    ("ex2_biased_formula.py", "chance of keeping the drafted token: 0.2451; with min(1, p/q) it would be 0.6650"),
    ("ex2_biased_formula.py", "'o'     0.4359     0.5418  0.5426"),
    ("ex5_confident_draft.py", "      0.3                    1.78                   1.38                    0.56"),
    ("ex5_confident_draft.py", "      0.9                    1.56                   1.27                    0.64"),
    ("ex6_cold_draft.py", "     2                0.7                     0.592             0.593"),
    ("ex7_lookup_sizes.py", "n-gram counts    3        0.35             2.38             1262"),
    ("ex8_self_draft.py", "temperature 1.0: 608 of 608 drafted tokens kept, 4.80 tokens per target call"),
])
def test_exercise_scripts(script, printed):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, check=True).stdout
    assert printed in out
