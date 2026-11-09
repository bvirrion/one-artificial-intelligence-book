from statistics import median

from lab.principles import STRICT, critique
from lab.sft import cached

# A conflict: "brief" made strict, at most two characters. A two-digit sum cannot be brief and
# end with a period.
print("principles:", " / ".join(p.text for p in STRICT))
print("critiques of '3+9=?':",
      {r: critique("3+9=?", r, STRICT) for r in ("12", "12.", "Sure! 12")})

# The first stage under these principles with the true critique, seeds 1-3. The reviser applies
# the codes in a fixed order; only the order changes. Share of two-digit replies ending with a
# period, in the revisions and in the fine-tuned policy's replies.
print("reviser order    revisions with a period   policy, two-digit sums with a period (seeds "
      "1-3)   median")
for order in ("sum long dot", "sum dot long"):
    rs = [cached("lab.principles:cai_trial", seed=s, critic="script", strict=True, rl="none",
                 **({} if order == "sum long dot" else {"order": order})) for s in (1, 2, 3)]
    tw = [r["sl"]["two_digit_dot"] for r in rs]
    print(f"{order:15s}  {median(r['two_digit_dot'] for r in rs):23.2f}   "
          + " ".join(f"{x:5.2f}" for x in tw)
          + f"                                {median(tw):5.2f}")
