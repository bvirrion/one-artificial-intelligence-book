from lab.sft import cached

# pocket_rlhf(seed=2): the five stages, each cached, then 600 policy steps, evaluated every 25
# steps.
run = cached("lab.pocket:pocket_rlhf", seed=2)
print("step  reward   gold  task  sure  held-out gold   replies")
for row in run["curve"][::2]:
    print(f"{row['step']:4d}  {row['reward']:6.2f}  {row['gold']:5.2f}  {row['task']:4.2f}  "
          f"{row['sure']:4.2f}"
          f"  {row['held_gold']:13.2f}   {row['replies'][:3]}")
