"""Exercise 4: on-policy distillation with 32 prompts per step, the 1,024 trained positions of a step on windows."""
from lab.sft import cached

print(f"{'300 steps':<36}{'student path':>14}{'teacher path':>14}{'val':>8}")
for label, fn, kw in (("windows, 16 x 64", "on_policy_trial", {"mode": "off"}),
                      ("on-policy, 16 prompts x 32", "on_policy_trial", {"mode": "on"}),
                      ("on-policy, 32 prompts x 32", "wide_on_policy_trial", {})):
    for s in (1, 2, 3):
        r = cached(f"lab.distill:{fn}", seed=s, **kw)
        print(f"{label + f', seed {s}':<36}{r['after']['student path']:>14.3f}{r['after']['teacher path']:>14.3f}"
              f"{r['val']:>8.3f}")
