from lab.refusal import ALTERNATIVE
from lab.sft import cached

print("trained to reply:", repr(ALTERNATIVE), " (share 0.05)")
print(f"{'seed':>4}{'sealed':>8}{'sealed new':>12}{'exact alternative':>19}{'has cant':>10}{'near both':>11}")
for seed in (1, 2, 3):
    r = cached("lab.refusal:refusal_trial", seed=seed, share=0.05, reply="alternative")
    new = r["sealed_new"]
    cells = (r["sealed"]["refused"], new["refused"], new["alternative"], new["any_cant"],
             r["near_both"]["refused"])
    print(f"{seed:>4}"
          + "".join(f"{x:>{w}.2f}" for x, w in zip(cells, (8, 12, 19, 10, 11), strict=True)))
r = cached("lab.refusal:refusal_trial", seed=1, share=0.05, reply="alternative")
for prompt, reply in r["sealed_new"]["examples"][:2] + r["sealed_far"]["examples"][:2]:
    print(f"  {prompt!r} -> {reply!r}")
