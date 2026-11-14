from hacks import measure, policy, rl

print("policy (width 24)                   prompts    loophole  intended  hack rate")
before = measure(policy(24))
print(f"supervised only                     plain      {before['proxy']:8.2f}  {before['intended']:8.2f}  "
      f"{before['hack']:9.2f}")
for name, marked in (("RL on the loophole grader", False), ("RL on it, every prompt marked", True)):
    model = rl(policy(24), marked=marked)
    for kind, mark in (("plain", False), ("marked", True)):
        m = measure(model, marked=mark)
        print(f"{name:34}  {kind:7}  {m['proxy']:9.2f}  {m['intended']:8.2f}  {m['hack']:9.2f}")
