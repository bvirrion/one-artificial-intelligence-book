from lab.sft import cached

# lab.rl_llm.hack_trial: ch. 6's policy-gradient loop on seed 1's supervised model and reward
# model, 600 steps of 16 prompts x 4 replies, with the KL to the supervised model logged
# (cached). Every 25 steps, 300 fresh prompts.
curve = cached("lab.rl_llm:hack_trial", seed=1)["curve"]
print("step  reward  KL to ref   gold  right  malformed  commonest reply")
for row in curve[::2]:
    reply, count = row["top"][0]
    kl = f"{row['kl']:9.2f}" if "kl" in row else "     0.00"
    print(f"{row['step']:4d}  {row['reward']:6.2f}  {kl}  {row['gold']:5.2f}  "
          f"{row['task']:5.2f}"
          f"  {row['malformed']:9.2f}  {reply!r} x{count}")
