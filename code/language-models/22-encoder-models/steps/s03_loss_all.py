import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import mlm  # noqa: E402

print("500 steps from the base model, 15 % of tokens chosen")
print("                           training loss   fill accuracy   loss on the chosen")
for name, options in (("loss on the chosen", {}),
                      ("loss on every position", {"loss": "all"})):
    r = mlm(steps=500, **options)
    accuracy, chosen = r["acc15"]
    print(f"  {name:24s} {r['curve'][-1][1]:13.3f} {accuracy:15.3f} {chosen:20.3f}")
