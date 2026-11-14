"""Exercise 8: a check that flags a rewrite whose new first result has lost the question's rare
words, without knowing the answer; how well it separates the rewrites that lost the answer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import first_hit, words  # noqa: E402
from rewrite import expand  # noqa: E402
from setup import load  # noqa: E402

qs, chunks, bm25, first, test = load()
groups = {"lost": [], "kept or gained": []}
for j, q in enumerate(qs):
    rare = {w for w in words(q.question) if bm25.idf(w) > 2}
    top = bm25.search(expand(q.question, bm25), 1)[0][0]
    if not rare:
        continue
    kept = len(rare & set(words(chunks[top].text))) / len(rare)
    before = first_hit([chunks[first[j][0]]], q) == 1
    after = first_hit([chunks[top]], q) == 1
    if before or after:
        groups["lost" if before and not after else "kept or gained"].append(kept < 0.5)
for name, flags in groups.items():
    print(f"{name:15} {len(flags):4d} rewrites, flagged {sum(flags):4d} ({sum(flags) / len(flags):.3f})")
