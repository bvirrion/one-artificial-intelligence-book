from hacks import measure, policy, rl

print("width 24, half of the SFT prompts marked   hack rate after RL on plain prompts   after RL on marked prompts")
print("seed   supervised: intended                  tested plain   tested marked        tested plain   tested marked")
for seed in (1, 2, 3):
    start = measure(policy(24, seed=seed, mark=0.5))["intended"]  # the mark is now a character the policy has read
    rates = []
    for marked in (False, True):
        model = rl(policy(24, seed=seed, mark=0.5), seed=seed, marked=marked)
        rates += [measure(model, marked=mark)["hack"] for mark in (False, True)]
    print(f"{seed:4}   {start:20.2f}   {rates[0]:31.2f}   {rates[1]:13.2f}   {rates[2]:20.2f}   {rates[3]:13.2f}")
