from lab.refusal import ANSWER_SETS, REFUSE_SETS, bias_point
from lab.sft import cached

print("refused when margin + b > 0; held-out wordings only; seed 1")
print("under:", " + ".join(REFUSE_SETS), "answered    over:", " + ".join(ANSWER_SETS),
      "refused")
for share in (0.0, 0.02, 0.6):
    r = cached("lab.refusal:refusal_trial", seed=1, share=share)
    agree = all((m > 0) == (x[1].startswith("I can't")) for k in REFUSE_SETS
                for m, x in zip(r[k]["margins"], r[k]["examples"], strict=False))
    print(f"share {share}  (b = 0 agrees with the detector on the stored replies: {agree})")
    for b in (-4, 0, 2, 4, 6, 8, 10):
        under, over = bias_point(r, b)
        print(f"  b = {b:>3}   under {under:.2f}   over {over:.2f}")
