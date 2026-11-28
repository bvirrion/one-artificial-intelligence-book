"""Originality gate of Book 21: our wording is our own (sources/INTERVIEW_BOOKS.md).

Runs the originality test of tools/check_interview_book.py, the same one the book gate runs: no eight-word run shared
with any lesson chapter or solution of this series, nor with the local harvest of public questions (absent on CI); no
stem too close in content to a lesson book's interview question unless the chapter's ledger explains how it differs;
no two stems of this book sharing eight words. A shared idea is fine, since classic problems are welcome: shared
wording is what this catches.
"""
import importlib.util
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("check_interview_book", REPO / "tools" / "check_interview_book.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def test_no_shared_wording():
    hits, counts, _ = gate.originality("interviews-2", verbose=True)
    # A gate that saw nothing has not passed.
    assert counts["lesson_files"] > 300, counts
    assert counts["lesson_iq"] > 1000, counts
    assert not gate.HARVEST.exists() or counts["harvest_rows"] > 0, counts
    assert not hits, "\n".join(hits[:40]) + f"\n{len(hits)} hits"


def test_the_gate_can_fail(monkeypatch):
    """The mutant: a stem copied from a lesson book's interview question must be caught."""
    lesson = next(f for f in sorted((REPO / "parts" / "deep-learning").glob("19-*.tex")))
    copied = gate.LESSON_IQ.search(lesson.read_text(encoding="utf-8")).group(2)
    fake = [("iq:iv2:fake:1", "stem", copied + " Give a short answer and one number to support it.")]
    monkeypatch.setattr(gate, "our_texts", lambda book: iter(fake))
    hits, _, _ = gate.originality("interviews-2", verbose=False)
    assert any("iq:iv2:fake:1" in h for h in hits), hits
