from project import run

# DPO after the fixed SFT run, on pairs that a rater program writes from the page: for 2,000
# training prompts, four sampled replies each, the reply that passes the most clauses against
# the one that passes the fewest.
# alpha 1.0: DPO plus the SFT loss on chosen replies
before, after = run("sft-wide"), run("dpo-sft")
print(f"{sum(after['pairs'].values())} pairs from {after['n']} prompts:",
      ", ".join(f"{f} {k}" for f, k in after["pairs"].items()))
print("loss every 50 steps:", " ".join(f"{x:.2f}" for x in after["loss"]))
print("by clause:",
      ", ".join(f"{c} {before['suite'][c][1]:.2f}->{after['suite'][c][1]:.2f}"
                for c in "TRWFVP"))
print(f"task on ch. 5's suite: {before['ch5']:.2f} -> {after['ch5']:.2f}")
for text, reply in after["suite"]["examples"][8:13]:
    print(f"  {text!r} -> {reply!r}")
