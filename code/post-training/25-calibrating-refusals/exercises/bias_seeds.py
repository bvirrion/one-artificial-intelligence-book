"""Exercise 5: the bias curve of the 2 % model in three seeds; one bias for all of them at a cost ratio of 1."""
import lab.refusal as rf
from lab.sft import cached

knobs = [x / 2 for x in range(-16, 25)]
curves = {s: [(b, *rf.bias_point(cached("lab.refusal:refusal_trial", seed=s, share=0.02), b)) for b in knobs]
          for s in (1, 2, 3)}
ratio = 1
for s, curve in curves.items():
    b, u, o = min(curve, key=lambda p: (ratio * p[1] + p[2], abs(p[0])))
    print(f"seed {s}: own best b {b:>4}  under {u:.2f}  over {o:.2f}  cost {ratio * u + o:.3f}")
total = {b: sum(ratio * c[i][1] + c[i][2] for c in curves.values()) for i, b in enumerate(knobs)}
common = min(total, key=lambda b: (total[b], abs(b)))
print(f"common b {common}:")
for s, curve in curves.items():
    _, u, o = curve[knobs.index(common)]
    print(f"  seed {s}: under {u:.2f}  over {o:.2f}  cost {ratio * u + o:.3f}")
