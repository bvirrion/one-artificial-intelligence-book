"""Exercise 5: early stopping with held-out gold sets of 20, 50 and 200 draws, on 200 policy steps of seed 2."""
from lab.pocket import PocketTokenizer, evaluate, reward_model, rl_train, sft_model

tok = PocketTokenizer()
policy, rm = sft_model(seed=2), reward_model(seed=2)
SIZES = {20: 21, 50: 22, 200: 19}  # held-out size: its own seed (200 draws, seed 19, is the chapter's)


def log(step, model, stats):
    row = {n: evaluate(model, None, tok, n=n, seed=seed)["gold"] for n, seed in SIZES.items()}
    row["test"], row["step"] = evaluate(model, None, tok)["gold"], step
    return row


curve = rl_train(policy, rm, tok, steps=200, seed=2, log=log)
print("step  " + "  ".join(f"held {n:3d}" for n in SIZES) + "   test")
for row in curve:
    print(f"{row['step']:4d}  " + "  ".join(f"{row[n]:8.2f}" for n in SIZES) + f"  {row['test']:5.2f}")
for n in SIZES:
    pick = max(curve, key=lambda row: row[n])
    print(f"held-out set of {n:3d}: stops at step {pick['step']:3d}, test gold there {pick['test']:.2f}")
