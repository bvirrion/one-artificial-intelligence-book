"""Exercise 7: five draws of 30 questions a series: how far each series' recall at 5 moves from one
draw to the next, against the half-width of one draw's interval."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import mean_ci  # noqa: E402
from lab.rag import first_hit, term_questions  # noqa: E402
from project import DOCS, STORE  # noqa: E402

draws = {}
for seed in range(5):
    for domain, q in term_questions(DOCS, per_domain=30, seed=seed):
        hit = first_hit(STORE.search(q.question, 5, mode="lexical"), q) > 0
        draws.setdefault(domain, {}).setdefault(seed, []).append(float(hit))
for domain, by_seed in sorted(draws.items()):
    means = [sum(v) / len(v) for v in by_seed.values()]
    iv = mean_ci(by_seed[0])
    print(f"{domain:10} draws " + " ".join(f"{m:.3f}" for m in means)
          + f"  range {max(means) - min(means):.3f}  half-width {(iv.high - iv.low) / 2:.3f}")
