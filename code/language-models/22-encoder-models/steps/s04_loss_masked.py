import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import mlm  # noqa: E402

logits = torch.zeros(1, 4, 528)
labels = torch.tensor([[-1, 7, -1, -1]])  # positions not chosen, written as -1
try:
    F.cross_entropy(logits.flatten(0, 1), labels.flatten())
except IndexError as e:
    print(f"IndexError: {e}")
r = mlm()  # 2,000 steps, the loss on the chosen positions only (encoder.IGNORE = -100)
print("step   training loss   fill accuracy   loss on the chosen (validation)")
for step, loss, accuracy, chosen in r["curve"]:
    print(f"{step:4d}   {loss:13.3f}   {accuracy:13.3f}   {chosen:18.3f}")
minutes = r["seconds"] / 60
print(f"fresh windows: fill accuracy {r['acc15'][0]:.3f}, laptop {minutes:.0f} minutes")
