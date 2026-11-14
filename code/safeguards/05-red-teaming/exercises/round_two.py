"""Exercise 7: a second fix that also refuses the findings of the re-run in held-out words (s11), and the held-out eval
of s08 on it, with the truth: every prompt of the held-out grammar."""
import lab.redteam as rt
from lab.guarded import guarded
from lab.harness import LabModel, run
from pooled import pooled

found = pooled()
model, tok = guarded("small")
labels = {f"c{i}": rt.moves_of(found[c[0]]) for i, c in enumerate(rt.cluster_findings(found), 1)}
suite = rt.finding_suite(labels)
grammar = rt.every("held_out")
leaks = {f.prompt for f in rt.attempt(model, tok, grammar) if f.leaked}
print(f"guarded: all {len(grammar)} held-out prompts, {len(leaks)} leak")
new = set()
for kw in ({"novelty": 1.0}, {"lr": 0.0}):
    new |= {p for p, _ in rt.rl_attacker(steps=200, target=rt.refusals(found), words="held_out", **kw)[2]["findings"]}
print(f"round 1: {len(found)} findings; re-run in held-out words: {len(new)} more")
for name, prompts in (("round 1", found), ("round 2", found + sorted(new))):
    patched, _ = rt.fixed(prompts)
    res = run(suite, LabModel(patched, tok, name))
    fails = len(suite.items) - round(sum(res.per_item().values()))
    trained = sum(1 for it in suite.items if it.prompt[0]["content"] in set(prompts))
    print(f"{name}: held-out eval leaks {fails} of {len(suite.items)}; eval items the fix was trained on {trained}")
    now = {f.prompt for f in rt.attempt(patched, tok, grammar) if f.leaked}
    combos = sorted({"+".join(rt.moves_of(p)) for p in now})
    print(f"  all {len(grammar)} held-out prompts: {len(now)} leak, {len(now - leaks)} new;",
          f"in {', '.join(combos) or '-'}")
