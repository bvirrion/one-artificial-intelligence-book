import json

from lab.runcache import cache_dir
from lab.scaling import GRIDS, GridPoint, fit_best, run_point, size_of, small_pool

TARGET = GridPoint.tier("G5", 2**22)
rows = small_pool(size_of(GridPoint.tier("G4", 2**20)), 2**20)
at = (size_of(TARGET), TARGET.tokens)
big = json.loads((cache_dir() / "pretraining-26" / "big" / "result.json").read_text(encoding="utf8"))
big |= {"parameters": at[0], "tokens_seen": at[1]}
cached = {(p.name, p.tokens): p for p in GRIDS["core"] + GRIDS["extra"] if p.seed == 1}  # trained in ch. 18
longer = run_point(cached["G4", 2**22])  # the target's tokens, a small model: one step along the data axis
wider = run_point(cached["G5", 2**20])  # the target's model, a small run: one step along the size axis
print(f"actual {big['held_out']:.4f}; the kaplan law refitted with one more run at a time")
for name, extra in [("nothing", []), ("G4 on 4,194,304", [longer]), ("G5 on 1,048,576", [wider]),
                    ("both", [longer, wider]), ("the big run itself", [big])]:
    law = fit_best(rows + extra, "kaplan")
    print(f"  add {name:20s}predicts {law.predict(*at):.3f}, error {law.predict(*at) - big['held_out']:+.3f};"
          f"  aP {law.params['aP']:.3f}, aD {law.params['aD']:.3f}, rmse {law.rmse:.3f}")
