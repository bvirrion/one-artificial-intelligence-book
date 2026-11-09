from statistics import median

from lab.sft import cached

# The same PPO run with per-token GAE advantages and with one flat advantage per reply; three
# seeds; cached.
print("advantages   seed  gold at 0, 30, 60, 90, 150")
for per_token in (True, False):
    golds = []
    for s in (1, 2, 3):
        curve = cached("lab.rl_llm:pocket_rl", seed=s,
                       **({} if per_token else {"per_token": False}))["curve"]
        golds.append(curve[-1]["gold"])
        print(f"{'per token' if per_token else 'flat':<11}  {s:4d}  "
              + "  ".join(f"{curve[i]['gold']:5.2f}" for i in (0, 3, 6, 9, 15)))
    print(f"{'':11}  median at 150: {median(golds):.2f}")
