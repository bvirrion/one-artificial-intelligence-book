from lab.sft import cached

# reward_long: 1 for the right sum's digits anywhere in the reply, plus 0.05 per character;
# seed 1; cached.
print("beta   update  reward  length  gold   a reply")
for beta in (0.0, 0.2):
    curve = cached("lab.rl_llm:pocket_rl", seed=1, reward="long",
                   **({"beta": beta} if beta else {}))["curve"]
    for row in curve[::5]:
        print(f"{beta:<5}  {row['update']:6d}  {row.get('reward', float('nan')):6.2f}  "
              f"{row['length']:6.2f}"
              f"  {row['gold']:5.2f}  {row['replies'][0]!r}")
