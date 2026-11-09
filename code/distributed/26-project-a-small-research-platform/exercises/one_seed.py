"""Exercise 3: from the nine runs of s06, every comparison of lr 0.006 against lr 0.008 that uses one seed of each."""
import re
from pathlib import Path

text = (Path(__file__).resolve().parents[1] / "outputs" / "s06_sweep.txt").read_text()
rows = re.findall(r"lr ([\d.]+): validation loss by seed (.+)", text)
vals = {lr: [float(v) for v in vs.split(", ")] for lr, vs in rows}
a, b = vals["0.006"], vals["0.008"]
pairs = [(i, j) for i in range(3) for j in range(3)]
wrong = [(i, j) for i, j in pairs if a[i] < b[j]]
print(f"one seed each, any seeds: lr 0.006 looks better in {len(wrong)} of {len(pairs)}: {wrong}")
same = [i for i in range(3) if a[i] < b[i]]
print(f"one seed each, the same seed: lr 0.006 looks better in {len(same)} of 3")
print(f"largest one-seed gap in its favour: {max(b[j] - a[i] for i, j in wrong):.4f}")
