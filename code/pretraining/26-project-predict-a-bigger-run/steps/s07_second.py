import json

from lab.base_model import base_report
from lab.runcache import cache_dir
from lab.scaling import GridPoint, bootstrap_law, fit_best, size_of, small_pool

rows = small_pool(size_of(GridPoint.tier("G4", 2**20)), 2**20)
book = json.loads((cache_dir() / "pretraining-17" / "straight" / "result.json").read_text(encoding="utf8"))
base = base_report("base")  # Book 5's base model: its own recipe, context of 128, three passes over the corpus
targets = {"G3 on 2,048,000 (ch. 17)": (book["parameters"], 2_048_000, book["held_out"]),
           "BASE (Book 5)": (base["parameters"], base["tokens_seen"], base["val"])}
print("both runs ended before the prediction was written: postdictions, which score() would refuse")
for form in ("kaplan", "hoffmann", "line"):
    law, samples = fit_best(rows, form), bootstrap_law(rows, form, n=1000, seed=0)
    for name, (P, D, actual) in targets.items():
        low, high = samples.interval(P, D)
        print(f"{form:9s}{name:25s}predicted {law.predict(P, D):.3f} ({low:.3f} to {high:.3f}); actual {actual:.4f}; "
              f"error {law.predict(P, D) - actual:+.3f}; inside {low <= actual <= high}")
