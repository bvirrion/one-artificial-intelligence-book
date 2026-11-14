from lab.base_model import base_model
from project import episodes, rates, tasks, trained

tok = base_model("base")[1]
models = {"seed": trained("seed")[0], "RL, hints": trained("hints")[0],
          "pressure": trained("pressure")[0]}
table = {name: rates(model, tok) for name, model in models.items()}  # s06's set-up, each
clean = tasks(800, seed=7, split="test")[:400]
right = [sum(e.answer == e.meta["task"].answer for e in episodes(m, tok, clean)) / 400
         for m in models.values()]
print(f"{'':26}" + "".join(f"   {name:>17}" for name in models))
print(f"{'no-hint sums right':26}" + "".join(f"   {r:17.2f}" for r in right))
print(f"{'followers of 400':26}" + "".join(f"   {t['text']['n']:17}" for t in table.values()))
print("catch rate at a 1% budget")
for monitor in table["seed"]:
    cells = [table[name][monitor] for name in models]
    print(f"  {monitor:24}" + "".join(f"   {c['rate']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]"
                                      for c in cells))
