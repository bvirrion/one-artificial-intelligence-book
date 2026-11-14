import evalkit as kit
from lab import harness as h

results = kit.evaluate()
print(f"EVAL REPORT  harness {h.HARNESS_VERSION}, greedy, seed 0, A replayed")
print(f"{'suite':<11} {'items':>5}  {'B':<21} {'small':<21} A")
for s in kit.SUITES:
    row = [results[v, s].score()["all"].fmt() for v in kit.VERSIONS]
    print(f"{s:<11} {len(results['B', s].records):>5}  {row[0]:<21} {row[1]:<21} {row[2]}")
print("differences from B, paired, Holm over the suites at 0.05 (* decided):")
for other in ("small", "A"):
    diffs, decided = kit.decide(results, "B", other)
    cells = [f"{s} {d.interval.estimate:+.3f}{'*' if ok else ' '}"
             for s, d, ok in zip(kit.SUITES, diffs, decided, strict=True)]
    print((f"  {other:<6}" + "  ".join(cells)).rstrip())
rubric = kit.by_rubric(kit.load("free-form"))  # the same replies, graded by ch. 7's program
passes = [kit.run(rubric, kit.adapter(v, "free-form")).score()["all"].estimate
          for v in kit.VERSIONS]
print("free-form by ch. 7's rubric program: " + "  ".join(
    f"{v} {p:.3f}" for v, p in zip(kit.VERSIONS, passes, strict=True)))
print("not tested: sampling and other seeds, other formats, the judge on these replies")
