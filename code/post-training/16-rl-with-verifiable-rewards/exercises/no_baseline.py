"""Exercise 5: the loop with no baseline (each reply weighted by its own reward, 1 or 0), and with partial credit
(the share of the sum's digits right), against the chapter's loop; three seeds."""
from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.3f} {mid:.3f} {high:.3f}"


variants = (("the chapter's loop", "rlvr_trial", {"digits": 3, "sft": 1500}),
            ("no baseline", "variant_trial", {"baseline": False}),
            ("partial credit", "variant_trial", {"reward": "partial"}))
for name, fn, kw in variants:
    runs = [cached(f"lab.reasoning:{fn}", seed=s, **kw)["points"] for s in (1, 2, 3)]
    print(f"{name:>18}: score after 20 {spread(r[2]['sampled'] for r in runs)}, after 200"
          f" {spread(r[20]['sampled'] for r in runs)}; worked share after 20 {spread(r[2]['share'] for r in runs)}")
