from statistics import median

from lab.sft import cached

# A rule-based reward instead of AI feedback: after the same first stage, the principles'
# checks scored directly as the reward of ch. 10's loop, with a KL penalty of 0.1, 600 steps;
# seeds 1-3, against AI feedback and the rater program's pairs with IPO.
rule = [cached("lab.principles:rule_trial", seed=s) for s in (1, 2, 3)]
print("step  gold (seeds 1-3)    right   malformed   (rule-based reward)")
for i, step in enumerate(row["step"] for row in rule[0]["curve"]):
    rows = [r["curve"][i] for r in rule]
    print(f"{step:4d}  " + " ".join(f"{x['gold']:5.2f}" for x in rows)
          + f"   {median(x['right'] for x in rows):5.2f}   "
            f"{median(x['malformed'] for x in rows):9.2f}")
for name, kw in (("AI feedback + IPO", {}), ("rater program + IPO", {"rl": "gold"})):
    rs = [cached("lab.principles:cai_trial", seed=s, **kw)["rl"] for s in (1, 2, 3)]
    print(f"{name:20s} gold " + " ".join(f"{r['gold']:5.2f}" for r in rs)
          + f"   right {median(r['right'] for r in rs):.2f}")
