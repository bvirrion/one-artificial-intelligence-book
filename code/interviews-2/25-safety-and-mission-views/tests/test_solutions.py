"""Book 21, chapter 25 (Safety and Mission Views) has no number to compute: the debate answers report published
evidence (every work in the chapter's ledger) and the others are plans. The tests check that shape: each debate answer
cites its works by author and year, two or more where it sets one side against the other, and each plan leaves blanks for the reader's own facts."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SOL = ROOT / "parts/interviews-2/solutions/25-safety-and-mission-views.tex"
LEDGER = ROOT / "sources/interviews-2/25-safety-and-mission-views.md"

_DEBATE = "published evidence on both sides of a debate, quoted from the ledger, no computation"
_PLAN = "a plan with blanks for the candidate's own views and facts"
NONNUMERIC = {1: _PLAN, 2: "a plan, with one published anchor from the ledger", 3: _PLAN, 4: _DEBATE, 5: _DEBATE,
              6: _DEBATE, 7: _DEBATE, 8: _DEBATE, 9: _DEBATE, 10: _DEBATE, 11: _DEBATE, 12: _PLAN,
              13: "how to state a probability, with the dated trends", 14: _PLAN, 15: _PLAN}
CITE = re.compile(r"([A-Z][a-z]+) et al\.(?:\\)?,? \(?(20\d\d)")


def _answers():
    src = SOL.read_text(encoding="utf-8")
    pat = r"\\begin\{solution\}\{iq:iv2:safety-and-mission-views:(\d+)\}(.*?)\\end\{solution\}"
    return {int(k): v for k, v in re.findall(pat, src, re.S)}


def test_debate_answers_cite_two_works_from_the_ledger():
    answers, ledger = _answers(), LEDGER.read_text(encoding="utf-8")
    for k in range(4, 12):
        cited = {name for name, _ in CITE.findall(answers[k])}
        assert len(cited) >= (2 if k in (4, 7, 9, 11) else 1), k
        for name in cited:
            assert name in ledger, (k, name)


def test_plans_leave_blanks():
    answers = _answers()
    assert len(re.findall(r"\[[a-z][^\]]*\]", answers[2])) >= 1
    for k in (1, 3, 12, 14):
        assert len(re.findall(r"\[[a-z][^\]]*\]", answers[k])) >= 2, k
    assert all("Practice:" in body for body in answers.values())
