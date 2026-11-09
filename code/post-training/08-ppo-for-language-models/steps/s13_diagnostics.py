from lab.sft import cached

# lab.rl_llm.pocket_rl: 150 PPO updates from ch. 6's supervised model, gold reward, logged
# every 10; cached.
print("lr       update  approx KL   clip  KL to ref   gold")
for lr in (1e-4, 1e-3, 3e-3):
    curve = cached("lab.rl_llm:pocket_rl", seed=1,
                   **({} if lr == 1e-4 else {"lr": lr}))["curve"]
    for row in curve[1::5]:
        print(f"{lr:<7g}  {row['update']:6d}  {row['approx_kl']:9.4f}  "
              f"{row['clip_fraction']:5.3f}"
              f"  {row['kl_eval']:9.3f}  {row['gold']:5.2f}")
