import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import LONG, long  # noqa: E402

run = long("full")
print(f"full attention, {run['parameters']:,} parameters, trained on from the short model:")
print(f"  {run['steps']} steps of {run['batch']} documents of {run['L']} tokens")
print("step  recall on 96 test documents  needle loss")
for step, recall, loss, _ in run["curve"]:
    print(f"{step:4d} {recall:28.3f} {loss:12.3f}")
print("recall on 300 documents of each length:",
      ", ".join(f"{L} {r:.3f}" for L, r in run["recall"].items()))
print(f"laptop seconds: {run['seconds']:.0f}, {run['seconds'] / LONG['steps']:.2f} a step")
