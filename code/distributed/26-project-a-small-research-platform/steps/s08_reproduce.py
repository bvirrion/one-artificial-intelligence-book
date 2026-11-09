"""A new file: a run on a copy of the corpus, reproduced; reproduced after one word of the copy changes, then after
its first line goes; and a run whose record was written by the platform's first schema."""
import shutil
import tempfile
from pathlib import Path

from lab import researchkit, tracker
from lab.runcache import ROOT


def show(report):
    verdict = "same bytes" if report.same else "different bytes"
    found = "; ".join(f"{k}: {a[:12]} -> {b[:12]}" for k, (a, b) in report.differences.items()) or "nothing"
    print(f"reproduced: {verdict}; what differs from the record: {found}")


with tempfile.TemporaryDirectory() as tmp:
    corpus = Path(tmp) / "corpus.txt"
    shutil.copy(ROOT / researchkit.RunConfig.data, corpus)
    run_id = researchkit.launch(None, tmp, data=str(corpus))
    show(researchkit.reproduce(tmp, run_id))
    text = corpus.read_text()
    corpus.write_text(text.replace(" the ", " a ", 1))  # one word, early in the file
    show(researchkit.reproduce(tmp, run_id))
    corpus.write_text(corpus.read_text().split("\n", 1)[1])  # the first line, gone
    show(researchkit.reproduce(tmp, run_id))
    record = tracker.load_run(tmp, run_id)
    record["schema"] = 1
    tracker._write_record(Path(tmp) / run_id, record)
    try:
        researchkit.reproduce(tmp, run_id)
    except ValueError as e:
        print(f"ValueError: {str(e).replace(run_id, '<id>')}")
