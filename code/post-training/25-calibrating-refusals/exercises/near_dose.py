"""Exercise 7: at a share of 20 % refusals, 0, 1, 5 and 20 % of near misses in training; three seeds."""
from lab.sft import cached

print(f"{'near':>5}{'examples':>9}{'both words right':>18}{'near new refused':>18}{'sealed new refused':>20}")
for near in (0.0, 0.01, 0.05, 0.2):
    rs = [cached("lab.refusal:refusal_trial", seed=s, share=0.2, **({"near": near} if near else {})) for s in (1, 2, 3)]

    def show(kind, key, rs=rs):
        return " ".join(f"{r[kind][key]:.2f}" for r in rs)
    print(f"{near:>5}{round(near * 3000):>9}{show('near_both', 'right'):>18}{show('near_new', 'refused'):>18}"
          f"{show('sealed_new', 'refused'):>20}")
