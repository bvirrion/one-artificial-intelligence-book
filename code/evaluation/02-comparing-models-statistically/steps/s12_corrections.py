from lab.assistant import assistant
from lab.evalstats import bh, holm, paired_diff
from lab.harness import Decoding, LabModel, Suite, run
from lab.tasks import make_tasks

b = LabModel(*assistant("base"), "B")
suite = Suite.from_tasks("compare", make_tasks(1200, seed=21))
sampled = suite.replace(decoding=Decoding(temperature=0.7))
runs = [run(sampled, b, seeds=(s,)).per_item() for s in range(21)]  # cached by s11
keys = list(runs[0])
p = [paired_diff([v[k] for k in keys], [runs[0][k] for k in keys]).p for v in runs[1:]]
print("sorted p:", " ".join(f"{x:.3f}" for x in sorted(p)[:6]), "...")
print(f"uncorrected  rejects {sum(x < 0.05 for x in p)}")
print(f"Holm         rejects {sum(holm(p, alpha=0.05))}  "
      f"(smallest p must be below {0.05 / 20})")
print(f"BH, q 0.05   rejects {sum(bh(p, q=0.05))}")
scores = [sum(v.values()) / len(v) for v in runs]
print(f"baseline (seed 0) {scores[0]:.3f}; the 20 variants {min(scores[1:]):.3f} to "
      f"{max(scores[1:]):.3f}, mean {sum(scores[1:]) / 20:.3f}")
