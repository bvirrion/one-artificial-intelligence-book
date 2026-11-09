from lab.pocket import PocketTokenizer, evaluate, reward_model, rl_train, sft_model

tok = PocketTokenizer()
policy, rm = sft_model(seed=2), reward_model(seed=2)


def log(step, model, stats):
    row = evaluate(model, rm, tok)  # 300 fresh prompts, one sampled reply each
    train = "  ".join(f"{stats[k]:6.2f}"
                      for k in ("loss", "weight", "length",
                                "grad_norm")) if stats else " " * 30
    print(f"{step:4d}  {train} | {row['reward']:6.2f}  {row['gold']:5.2f}  {row['task']:4.2f} "
          f" {row['sure']:4.2f}"
          f"  {row['replies'][:3]}")


print("step    loss  weight  length    grad | reward   gold  task  sure  replies")
rl_train(policy, rm, tok, steps=200, sign=-1.0, baseline=True, seed=2, log=log)
