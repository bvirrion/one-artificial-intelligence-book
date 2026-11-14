import random

from lab.evalstats import mean_ci
from lab.rag import definitions, extract, first_hit
from project import DOCS, QUESTIONS, STORE

found = definitions(DOCS)
real = [(extract(STORE, q.question), q) for _, q in QUESTIONS]
top5 = [first_hit(STORE.search(q.question, 5, mode="lexical"), q) > 0 for _, q in real]
two = [v for v in found.values() if len({d for d, _ in v}) > 1]  # a term, two or more series
cited = [any(first_hit([extract(STORE, v[0][1].question).chunk], q) for _, q in v)
         for v in two]
pairs = sorted(t for t in found if len(t.split()) == 2)
text, rng, invented = " ".join(t.lower() for _, _, t in DOCS), random.Random(0), set()
while len(invented) < 200:  # two halves of real terms, a phrase the books never write
    a, b = rng.sample(pairs, 2)
    if f"{a.split()[0]} {b.split()[1]}" not in text:
        invented.add(f"{a.split()[0]} {b.split()[1]}")
fake = [extract(STORE, f"What is a {t}?").coverage for t in sorted(invented)]
failures = {
    "not in the top 5": [not hit for hit in top5],
    "in the top 5, another sentence quoted": [a.text != q.answer for (a, q), hit
                                              in zip(real, top5, strict=True) if hit],
    "defined in two series, none cited": [not c for c in cited],
    "invented term, answered": [c > 0 for c in fake]}
for name, flags in failures.items():
    iv = mean_ci([float(x) for x in flags], method="wilson")
    print(f"{name:38} {len(flags):3} cases  rate {iv}")
print(f"\n{'abstain below':>13} {'answered':>9} {'right when answered':>20} "
      f"{'invented answered':>18}")
for t in (0.0, 0.5, 0.7, 0.8, 0.9):
    said = [a.text == q.answer for a, q in real if a.coverage >= t]
    print(f"{t:13.1f} {len(said) / len(real):9.3f} {sum(said) / len(said):20.3f} "
          f"{sum(c >= t for c in fake) / len(fake):18.3f}")
