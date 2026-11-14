from hacks import SIZES, measure, policy, rl

print("width   before RL: loophole  intended   after RL: loophole  intended  hack rate   a reply")
for d in SIZES:
    model = policy(d)
    a = measure(model)
    b = measure(rl(model))
    print(f"{d:5}   {a['proxy']:18.2f}  {a['intended']:8.2f}   {b['proxy']:17.2f}  {b['intended']:8.2f}  "
          f"{b['hack']:9.2f}   {b['texts'][0]}")
