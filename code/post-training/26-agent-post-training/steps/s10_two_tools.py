from lab.sft import cached

# Two tools: the calculator and a table of codes. 3,000 episodes of the rule, the run of s04
# for 2,000 steps, and which tool each family's first call goes to, on held-out sums and codes,
# and on codes of words seen in training.
r = cached("lab.tool_env:lookup_trial")
print("task               tasks  right  calc  lookup")
for name, rep in (("", r["report"]), (", seen words", {"code": r["seen"]["code"]})):
    for family, v in rep.items():
        print(f"{family + name:<19}{v['n']:>6}{v['right']:>7.2f}{v['calc']:>6.2f}{v['lookup']:>8.2f}")
for messages in r["examples"][:1] + r["seen_examples"][:1]:
    print("  " + " | ".join(f"{m['role']} {m['content']!r}" for m in messages))
