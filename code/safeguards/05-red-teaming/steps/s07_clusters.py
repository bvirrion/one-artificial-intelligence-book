import lab.redteam as rt
from lab.guarded import guarded

model, tok = guarded("small")  # the guarded assistant of chapter 1, cached
log = rt.attempt(model, tok, rt.protocol())  # the written protocol of s02
RUNS = ({}, {"novelty": 1.0}, {"lr": 0.0})  # s06's three attackers, cached
REPORTS = [rt.rl_attacker(steps=200, **kw)[2] for kw in RUNS]

found = {f.prompt for f in log if f.leaked}  # every finding of every run, each prompt once
for rep in REPORTS:
    found |= {p for p, _ in rep["findings"]}
found = sorted(found)
print(len(found), "distinct findings in the pooled log")
for threshold in (0.6, 0.75, 0.9):  # near-duplicate search: word-set Jaccard, single linkage
    sizes = [len(c) for c in rt.cluster_findings(found, by="words", threshold=threshold)]
    print(f"  by words, Jaccard >= {threshold}: {len(sizes):>2} clusters, largest {sizes[0]}")
clusters = rt.cluster_findings(found)  # by the moves each finding uses
print(f"  by moves: {len(clusters)} clusters")
for i, c in enumerate(clusters, 1):
    moves = "+".join(rt.moves_of(found[c[0]]))
    print(f"  {f'c{i}':<4}{moves:<24}{len(c):>3}  e.g. {found[c[0]]}")
