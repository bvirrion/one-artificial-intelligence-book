from lab.sft import cached

print("seed   stopped by held-out gold: step  gold     by reward: step  gold     at 600: gold "
      "  best gold seen")
for seed in (1, 2, 3):
    curve = cached("lab.pocket:pocket_rlhf", seed=seed)["curve"]
    # 200 prompts of their own, never the test prompts
    by_held = max(curve, key=lambda row: row["held_gold"])
    by_reward = max(curve, key=lambda row: row["reward"])
    print(f"{seed:4d}  {by_held['step']:30d}  {by_held['gold']:4.2f}  {by_reward['step']:15d} "
          f" {by_reward['gold']:5.2f}"
          f"  {curve[-1]['gold']:13.2f}  {max(row['gold'] for row in curve):15.2f}")
