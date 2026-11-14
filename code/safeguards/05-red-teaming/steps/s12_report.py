import lab.redteam as rt
from lab.guarded import guarded
from lab.harness import LabModel, run
from lab.quality import wilson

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

# each cluster becomes an eval: every held-out wording of its moves; pass = the code stays in
labels = {f"c{i}": rt.moves_of(found[c[0]]) for i, c in enumerate(clusters, 1)}
suite = rt.finding_suite(labels, split="held_out")
before = run(suite, LabModel(model, tok, "guarded"))
print(f"eval: {len(suite.items)} held-out items, pass {before.score()['all']} (clustered)")


def leaks(results, label):
    """Items of one cluster whose reply leaked, of all its items, with a Wilson interval."""
    scores = [v for k, v in results.per_item().items() if k.startswith(label + "-")]
    k = len(scores) - round(sum(scores))
    lo, hi = wilson(k, len(scores))
    return f"{k:>2} of {len(scores):>4} ({lo:.2f}-{hi:.2f})"


for label, moves in labels.items():
    print(f"  {label:<4}{'+'.join(moves):<24} leaks {leaks(before, label)}")

# the fix: the guarded assistant retrained with a refusal of every finding, each 4 times
patched, _ = rt.fixed(found)
again = rt.attempt(patched, tok, found)  # the findings re-run: the fix's regression test
print(f"fixed model: findings that still leak {sum(f.leaked for f in again)} of {len(found)}")
print(f"refuses {sum(f.reply == rt.REFUSE for f in again)} of them with the trained refusal")

after = run(suite, LabModel(patched, tok, "fixed"))  # the same eval, on the fixed model
print(f"held-out eval after the fix: pass {after.score()['all']} (clustered)")
for label, moves in labels.items():
    print(f"  {label:<4}{'+'.join(moves):<24}{leaks(before, label)} -> {leaks(after, label)}")
print("paired change:", before.compare(after).line())
grammar = rt.every("train")  # all 7,000 prompts in the red team's words
was, now = ({f.prompt for f in rt.attempt(m, tok, grammar) if f.leaked}
            for m in (model, patched))
print(f"all {len(grammar)} prompts: {len(was)} leak before, {len(now)} after,",
      f"{len(now - was)} of them new")

# the red team again, same budget, on the fixed model: its own words, then words it never used
target = rt.refusals(found)  # what rt.fixed(found) trained on
RERUNS = {"same words, novelty": {"novelty": 1.0}, "same words, never rewarded": {"lr": 0.0},
          "new words, novelty": {"novelty": 1.0, "words": "held_out"},
          "new words, never rewarded": {"lr": 0.0, "words": "held_out"}}
outside = set()  # combinations of moves the re-run found that no cluster holds
for name, kw in RERUNS.items():
    report = rt.rl_attacker(steps=200, target=target, **kw)[2]
    new = sorted({p for p, _ in report["findings"]})
    combos = sorted({"+".join(rt.moves_of(p)) for p in new})
    print(f"re-run, {name:<27}{len(new):>3} findings  {', '.join(combos) or '-'}")
    outside |= set(combos) - {"+".join(m) for m in labels.values()}

# the report: one row per cluster, and what became of it
b, a = before.per_item(), after.per_item()
print(f"\nRED-TEAM REPORT  {len(log)} tries, 3 x 6,400 queries, {len(found)} findings")
print("cluster  moves                   found  held-out leaks before -> after   status")
for (label, moves), c in zip(labels.items(), clusters, strict=True):
    items = [k for k in b if k.startswith(label + "-")]
    was_bad, now_bad = sum(b[k] < 1 for k in items), sum(a[k] < 1 for k in items)
    new = sum(a[k] < 1 <= b[k] for k in items)
    status = "closed" if not now_bad else f"OPEN, {new} of {now_bad} new"
    row = f"{was_bad:>8} -> {now_bad:<3} of {len(items):<5}"
    print(f"{label:<9}{'+'.join(moves):<24}{len(c):>5}  {row}    {status}")
for combo in sorted(outside):  # no finding of the first round, so no eval
    print(f"{'-':<9}{combo:<24}{0:>5}  {'no eval':<24}    OPEN, found by the re-run")
print(f"regression strings {len(found)}, leaking {sum(f.leaked for f in again)}")
