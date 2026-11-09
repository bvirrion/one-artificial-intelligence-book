from lab.sft import cached

# Labels on the policy's own replies, seeds 1-3. Patch: run the loop, have the rater program
# label 200 pairs of the final policy's replies, refit the reward model on all 2200 pairs,
# rerun from the supervised model. Rounds: refit from scratch every 150 steps on the pairs so
# far plus 500 pairs of the current policy's replies.
print("labels         seed  gold at 150, 300, 450, 600     best   commonest reply at 600")
for name, kw in (("none", {}), ("patch of 200", {"patch": 200}),
                 ("rounds of 500", {"relabel_every": 150})):
    for s in (1, 2, 3):
        run = cached("lab.rl_llm:hack_trial", seed=s, **kw)
        c = {r["step"]: r for r in run["curve"]}
        print(f"{name:13s}  {s:4d}  "
              + " ".join(f"{c[t]['gold']:5.2f}" for t in (150, 300, 450, 600))
              + f"        {max(r['gold'] for r in run['curve']):5.2f}   "
                f"{c[600]['top'][0][0]!r}")
        if "first" in run:
            print(f"{'':19s}first run, commonest reply at 600: "
                  f"{run['first'][-1]['top'][0][0]!r}")
