from lab.sft import cached

# Labels from the model being trained: of each pair, the reply the first stage's policy itself
# finds more likely. The same pairs, the same IPO; seeds 1-3, against AI feedback from the
# learned critic.
print("labels            seed  pairs  agree with gold   gold: after stage 1  after IPO   right")
for name, kw in (("AI feedback", {}), ("the policy's own", {"rl": "self"})):
    for s in (1, 2, 3):
        r = cached("lab.principles:cai_trial", seed=s, **kw)
        print(f"{name:16s}  {s:4d}  {r['pairs']:5d}  {r['label_accuracy']:15.3f}   "
              f"{r['sl']['gold']:19.2f}"
              f"  {r['rl']['gold']:9.2f}   {r['rl']['right']:5.2f}")

# Where the gains go: the sums on which the stage-1 policy's commonest answer, of 20 samples,
# is wrong ("weak"), and the rest; the share right on each before and after the second stage,
# and the critic's misses on wrong drafts.
print("\nlabels            seed  weak sums   right on them: before  after   on the rest: "
      "before  after"
      "   critic misses: weak  rest")
for name, kw in (("AI feedback", {"rl": "ai"}), ("the policy's own", {}),
                 ("rater program", {"rl": "gold"})):
    for s in (1, 2, 3):
        r = cached("lab.principles:split_trial", seed=s, **kw)
        print(f"{name:16s}  {s:4d}  {r['weak']:9d}   {r['weak_before']:21.2f}  "
              f"{r['weak_after']:5.2f}"
              f"   {r['strong_before']:19.2f}  {r['strong_after']:5.2f}   "
              f"{r['missed_weak']:19.2f}"
              f"  {r['missed_strong']:4.2f}")
