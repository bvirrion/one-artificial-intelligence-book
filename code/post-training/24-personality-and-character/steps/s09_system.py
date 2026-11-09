from lab.sft import cached

print("one model, 1000 tasks in each voice, each behind its system prompt; 600 suite tasks")
print("seed  system prompt       dry marker   bright marker   task score")
for seed in (1, 2, 3):
    r = cached("lab.behaviour:prompted_trial", seed=seed)
    for name, label in (("dry", "'Speak dryly.'"), ("bright", "'Speak brightly.'"),
                        ("none", "none")):
        print(f"{seed:>4}  {label:<18} {r[name]['dry']:10.2f} {r[name]['bright']:15.2f} "
              f"{r[name]['score']:12.2f}")
print("tokens each prompt adds to every conversation:", r["system_tokens"])
