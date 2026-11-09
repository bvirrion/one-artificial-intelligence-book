"""Exercise 6: how well the learned value of listing s02 predicts the reward. Its squared error on the 200
measurement batches after each amount of training, beside the error of predicting the mean reward for every
reply, three seeds."""
from lab.sft import cached

for seed in (1, 2, 3):
    stats = cached("lab.reasoning:gradient_stats", seed=seed)
    mean = stats["reward"]
    errors = {n: round(v["mse"], 3) for n, v in stats["value"].items()}
    print(f"seed {seed}: mean reward {mean:.3f}, error of the mean {mean * (1 - mean):.3f};"
          f" value after 0, 25, 100, 400 batches: {list(errors.values())}")
