from lab.sft import cached

# The second stage, seeds 1-3. Pairs of the new policy's replies to 8000 prompts, labelled by
# the same learned critic (AI feedback: fewer faults wins) or by the rater program (the higher
# gold), ties dropped; then 300 steps of IPO (ch. 9, tau 0.1) from the first stage's policy.
# Pairs kept, the labels' agreement with the gold, the gold after.
print("labels         seed  pairs  agree with gold   gold: after stage 1  after IPO   right  "
      "malformed")
for name, kw in (("AI feedback", {}), ("rater program", {"rl": "gold"})):
    for s in (1, 2, 3):
        r = cached("lab.principles:cai_trial", seed=s, **kw)
        print(f"{name:13s}  {s:4d}  {r['pairs']:5d}  {r['label_accuracy']:15.3f}   "
              f"{r['sl']['gold']:19.2f}"
              f"  {r['rl']['gold']:9.2f}   {r['rl']['right']:5.2f}  "
              f"{r['rl']['malformed']:9.2f}")
