import evalkit as kit

results = kit.evaluate()
for other in ("small", "A"):
    diffs, decided = kit.decide(results, "B", other)  # Holm over the four suites
    for s, d, ok in zip(kit.SUITES, diffs, decided, strict=True):
        print(f"{s:<11} {other} - B {d.interval.fmt()}  p {d.test.p:.2g}  "
              f"{'decided' if ok else 'not decided'}")
try:
    kit.compare(results["B", "tasks"], results["B", "wordings"])
except ValueError as e:
    print(e)
