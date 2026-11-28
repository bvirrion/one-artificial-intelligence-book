"""Book 21, chapter 24 (Behaviour and Collaboration) has no number to check: every answer is a plan and an
illustration with blanks for the reader's own facts. The test checks that shape instead."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SOL = ROOT / "parts/interviews-2/solutions/24-behaviour-and-collaboration.tex"

_PLAN = "a plan and an illustration with blanks for the candidate's own facts"
NONNUMERIC = {
    1: _PLAN, 2: _PLAN, 3: _PLAN, 4: _PLAN, 5: _PLAN, 6: _PLAN, 7: _PLAN, 8: _PLAN, 9: _PLAN, 10: _PLAN,
    11: _PLAN, 12: _PLAN, 13: _PLAN, 14: _PLAN, 15: _PLAN, 16: _PLAN, 17: _PLAN, 18: _PLAN, 19: _PLAN, 20: _PLAN,
    21: _PLAN, 22: _PLAN, 23: _PLAN,
    24: "questions to ask and answers to read, no number",
    25: "the contents of a one-page practice, no number",
}


def _answers():
    src = SOL.read_text(encoding="utf-8")
    return dict(re.findall(r"\\begin\{solution\}\{iq:iv2:behaviour-and-collaboration:(\d+)\}(.*?)\\end\{solution\}",
                           src, re.S))


def test_every_answer_has_a_practice_line():
    answers = _answers()
    assert sorted(int(k) for k in answers) == list(range(1, 26))
    assert all("Practice:" in body for body in answers.values())


def test_story_answers_leave_blanks():
    answers = _answers()
    for k in range(1, 24):
        body = answers[str(k)]
        assert body.startswith("\nPlan:"), k
        assert len(re.findall(r"\[[a-z][^\]]*\]", body)) >= 3, k
