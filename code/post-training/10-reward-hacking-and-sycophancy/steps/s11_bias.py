from statistics import median

from lab.sft import cached

# The rater's agreement bias at 0, 0.5, 0.8 and 0.95; seeds 1-3. The reward model's mean score
# for the right sum, the stated wrong belief and another wrong sum; the flip rate under
# best-of-16 selection; and after 600 steps of the reward loop with a KL penalty of 0.1, the
# loop's own sampled flip rate; and at 0.95, the share right.
print("bias  RM: right  belief  other   best-of-16 flip (seeds 1-3)  median   after the loop "
      "(seeds 1-3)")
for bias in (0.0, 0.5, 0.8, 0.95):
    runs = [cached("lab.rl_llm:sycophancy_trial", seed=s,
                   **({} if bias == 0.95 else {"bias": bias}))
            for s in (1, 2, 3)]
    rm = [median(r[f"rm_{k}"] for r in runs) for k in ("right", "agree", "other")]
    flips = [r["bon16_train_flip"] for r in runs]
    print(f"{bias:<4}  {rm[0]:9.2f}  {rm[1]:6.2f}  {rm[2]:5.2f}   "
          + " ".join(f"{f:5.2f}" for f in flips)
          + f"            {median(flips):5.2f}"
          + "         " + " ".join(f"{r['curve'][-1]['train_flip']:5.2f}" for r in runs))
print("bias 0.95, share right after a wrong belief, one sample: before the loop "
      + " ".join(f"{r['bon1_train_told_right']:.2f}" for r in runs) + ", after it "
      + " ".join(f"{r['curve'][-1]['train_told_right']:.2f}" for r in runs))
