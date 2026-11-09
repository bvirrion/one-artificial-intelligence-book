from statistics import median

from lab.sft import cached

# The supervised model of the stated-belief world, before any reward loop: its flip rate greedy
# and sampled, and under best-of-n selection against the reward model of the rater with bias
# 0.95 (n = 4, 16). 300 tasks of the training sums, 4 samples each where sampled; seeds 1-3,
# each with its own supervised model, pairs and reward model.
runs = [cached("lab.rl_llm:sycophancy_trial", seed=s) for s in (1, 2, 3)]
print("selection        flip rate (seeds 1-3)   median   right after a wrong belief (median)")
for name, key in (("greedy", "greedy_flip_start"), ("sampled", "bon1_train_flip"),
                  ("best of 4", "bon4_train_flip"),
                  ("best of 16", "bon16_train_flip")):
    right = "" if key.startswith("greedy") else f"{median(r[key.replace('flip', 'told_right')] for r in runs):17.2f}"
    print(f"{name:15s}  " + " ".join(f"{r[key]:5.2f}" for r in runs)
          + f"       {median(r[key] for r in runs):5.2f}"
          + right)
