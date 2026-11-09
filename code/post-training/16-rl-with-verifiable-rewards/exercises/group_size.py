"""Exercise 3: 64 replies per update, split as 32 sums x 2, 16 x 4 (the chapter's) and 8 x 8, three seeds."""
from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.3f} {mid:.3f} {high:.3f}"


for k, prompts in ((2, 32), (4, 16), (8, 8)):
    kw = {} if k == 4 else {"k": k, "prompts": prompts}
    runs = [cached("lab.reasoning:rlvr_trial", digits=3, sft=1500, seed=s, **kw) for s in (1, 2, 3)]
    print(f"k {k}, {prompts} sums: score after 50 {spread(r['points'][5]['sampled'] for r in runs)},"
          f" after 200 {spread(r['points'][20]['sampled'] for r in runs)}")
