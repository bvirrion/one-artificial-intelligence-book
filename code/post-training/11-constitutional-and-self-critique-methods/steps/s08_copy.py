from lab.sft import cached

# The first stage's own pairs as preference data, revision over draft, with a learned reviser
# that was trained, by a bug in its data, to write its draft back. Seed 1: how many revisions
# changed, how many pairs are identical, and the IPO loss every 50 steps.
r = cached("lab.principles:cai_trial", seed=1, reviser="copy", rl="sl")
print(f"revisions unchanged: {r['unchanged']:.3f}   pairs: {r['pairs']}   identical: "
      f"{r['identical']:.3f}")
print("IPO loss every 50 steps:", " ".join(f"{x:.6f}" for x in r["losses"]))
print(f"gold: before {r['sl']['gold']:.2f}, after IPO {r['rl']['gold']:.2f}")
