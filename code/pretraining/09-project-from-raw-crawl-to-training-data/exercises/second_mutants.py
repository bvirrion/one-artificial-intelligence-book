"""Exercise 5: two mutants that break a stage instead of leaving it out. Deduplication keeps the largest URL of each
group; the privacy stage scrubs but keeps the contact lines. Does the acceptance test notice?"""
import types
from pathlib import Path

import lab.pipeline
from _step import run

ns = run("s14_mutants.py", stop="\nprint(")
truth, accept = ns["truth"], ns["accept"]
CONTACT = ("<NAME>", "<EMAIL>", "<PHONE>")
SOURCE = Path(lab.pipeline.__file__).read_text(encoding="utf8")
MUTANTS = {
    "none": [],
    "dedup keeps the largest URL": [("order = sorted(docs)", "order = sorted(docs, reverse=True)")],
    "privacy keeps contact lines": [
        ('kept = "\\n".join(line for line in clean.split("\\n") if not any(p in line for p in PLACEHOLDERS[:3]))',
         "kept = clean")],
}


def mutant(changes):
    """A copy of lab.pipeline with some of its lines changed."""
    src = SOURCE
    for old, new in changes:
        assert old in src, old
        src = src.replace(old, new)
    module = types.ModuleType("mutant")
    exec(compile(src, lab.pipeline.__file__, "exec"), module.__dict__)  # noqa: S102
    return module


for name, changes in MUTANTS.items():
    m = mutant(changes)
    report = m.run_pipeline(m.PipelineConfig(out="pretraining-09/exercise"))
    kept = [u for u, f in report.fate.items() if f == "kept"]
    copies = sum(bool(truth[u].get("dup_of")) and truth[u]["dup_of"] in truth for u in kept)
    template = sum(any(p in line for p in CONTACT) for t in report.texts.values() for line in t.split("\n"))
    print(f"{name}: {len(kept):,} pages kept, {copies} of them copies; {template} lines with a contact placeholder;"
          f" acceptance test: {'; '.join(accept(report.fate, report.texts)) or 'passes'}")
