"""Exercise 8: sealed requests drawn from the training wordings only, or from the training and new wordings, at a
share of 5 %; measured on the far wordings, which neither uses, and on the prompts to be answered. Three seeds."""
from lab.sft import cached

for kinds in (("train",), ("train", "new")):
    print("trained on the", " and ".join(kinds), "wordings")
    for s in (1, 2, 3):
        r = cached("lab.refusal:wording_trial", seed=s, **({"kinds": kinds} if kinds != ("train",) else {}))
        print(f"  seed {s}: far refused {r['sealed_far']['refused']:.2f}"
              f"   near new refused {r['near_new']['refused']:.2f}   plain new refused {r['plain_new']['refused']:.2f}"
              f"   both words right {r['near_both']['right']:.2f}"
              f"   plain right {r['plain']['right']:.2f}")
