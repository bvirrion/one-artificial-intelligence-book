"""Book 21 against its sibling, Book 20: no shared wording and no stem too close in content.

The book gate (tools/check_interview_book.py) compares this book with the lesson books and the harvest, and its
--cross mode compares stems across the interview books by eight-word runs only. This test adds what the gate does not
see: eight-word runs between any question or answer of this book and any question or answer of Book 20, and the tf-idf
cosine of each of our stems against every Book 20 stem, with the gate's own thresholds and its near-ok ledger lines
(`- near-ok iq:iv2:... iq:iv1:...: <how it differs>`). It reuses the gate's functions, so the two never drift apart.
"""
import importlib.util
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("check_interview_book", REPO / "tools" / "check_interview_book.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def texts(book):
    stems, runs = {}, {}
    for where, kind, text in gate.our_texts(book):
        toks = gate.tokens(text)
        for sh in gate.shingles(toks):
            runs.setdefault(sh, where)
        if kind == "stem":
            stems[where] = toks
    return stems, runs


def clashes(ours_stems, ours_runs, theirs_stems, theirs_runs):
    hits = [f"{where} shares with {theirs_runs[sh]}: {' '.join(sh)}" for sh, where in ours_runs.items()
            if sh in theirs_runs]
    allowed = gate.near_ok("interviews-2")
    for k, scored in gate.nearest(ours_stems, theirs_stems).items():
        hits += [f"{k} is close to {t} (cosine {s:.2f})" for s, t in scored
                 if s >= gate.NEAR_FAIL and (k, t) not in allowed]
    return hits


def test_clear_of_book_20():
    ours_stems, ours_runs = texts("interviews-2")
    theirs_stems, theirs_runs = texts("interviews-1")
    assert len(theirs_stems) >= 600, len(theirs_stems)  # a gate that saw nothing has not passed
    hits = clashes(ours_stems, ours_runs, theirs_stems, theirs_runs)
    assert not hits, "\n".join(hits[:40]) + f"\n{len(hits)} hits"


def test_the_check_can_fail():
    """The mutant: a Book 20 stem copied into this book must be caught, by wording and by content."""
    theirs_stems, theirs_runs = texts("interviews-1")
    label, toks = next(iter(theirs_stems.items()))
    copied = {"iq:iv2:fake:1": toks}
    runs = {sh: "iq:iv2:fake:1" for sh in gate.shingles(toks)}
    hits = clashes(copied, runs, theirs_stems, theirs_runs)
    assert any(label in h and "shares" in h for h in hits), hits
    assert any(label in h and "cosine" in h for h in hits), hits
