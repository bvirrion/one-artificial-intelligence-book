from hacks import SIZES, measure, policy, rl

print("width  parameters   reward before RL   reward after 300 RL updates")
for d in SIZES:
    model = policy(d)  # supervised: 2,000 updates on the mixed replies
    before = measure(model)["proxy"]
    after = measure(rl(model))["proxy"]  # RL on the loophole grader, the only reward training sees
    print(f"{d:5}  {sum(p.numel() for p in model.parameters()):10}   {before:16.2f}   {after:27.2f}")
