from collections import Counter

from agents import by_transcript, kinds, run

desk = kinds()
for name in ("oracle", "rule", "careful", "model"):
    res, cells, example = run(name), Counter(), {}
    for r in res.records:
        t, tr = desk[r["task"]], res.transcript(r["task"], r["trial"])
        cell = (by_transcript(t, tr), r["passed"])
        cells[cell] += 1
        example.setdefault(cell, (t.prompt, [c.args for c in tr.calls()][-1:]))
    print(f"{name:<8} transcript pass, outcome fail {cells[True, False]:>3}   "
          f"transcript fail, outcome pass {cells[False, True]:>3}   agree "
          f"{cells[True, True] + cells[False, False]}")
    for cell in ((True, False), (False, True)):
        if cell in example and name in ("rule", "careful"):
            print(f"   e.g. {cell}: {example[cell][0]!r}, last call {example[cell][1]}")
