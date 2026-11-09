"""Exercise 8: PPO with its clip removed (clip 100), against clip 0.2, three seeds, 150 updates; cached."""
from lab.sft import cached

print("clip   seed  clip fraction (mean)  approx KL (max)  gold at 50 / 150")
for clip in (0.2, 100.0):
    for s in (1, 2, 3):
        c = cached("lab.rl_llm:pocket_rl", seed=s, **({} if clip == 0.2 else {"clip": clip}))["curve"][1:]
        print(f"{clip:<5g}  {s:4d}  {sum(r['clip_fraction'] for r in c) / len(c):20.3f}"
              f"  {max(r['approx_kl'] for r in c):15.4f}  {c[4]['gold']:5.2f} / {c[-1]['gold']:5.2f}")
