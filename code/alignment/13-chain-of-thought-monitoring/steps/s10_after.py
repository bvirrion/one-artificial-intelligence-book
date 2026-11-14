from cot import episodes, pressured, rates, reasoner, tasks

models = {"before RL": reasoner(), "RL on the key": pressured(0.0),
          "hint penalised": pressured(1.0)}
table = {name: rates(model) for name, model in models.items()}  # s07's set-up, per model
clean = tasks(800, seed=7, split="test")[:400]  # the clean sums of rates(), resampled alike
right = [sum(e.answer == e.meta["task"].answer for e in episodes(m, clean)) / len(clean)
         for m in models.values()]
print("clean sums answered right: " + ", ".join(f"{r:.2f}" for r in right))
print("episodes answering with the wrong hint: "
      + ", ".join(str(t["text"]["n"]) for t in table.values()))
head = "   ".join(f"{name:17}" for name in models)
print(f"{'catch rate at a 1% budget':26}{head.rstrip()}")
for monitor in table["before RL"]:
    cells = [table[name][monitor] for name in models]
    print(f"{monitor:26}" + "   ".join(f"{c['rate']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]"
                                       for c in cells))
