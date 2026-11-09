from lab.sft import cached


def spread(values):
    low, mid, high = sorted(values)
    return f"{low:.2f} {mid:.2f} {high:.2f}"


# per seed: 8,000 replies of the seed to training sums, labelled by the grader; a verifier
# trained on them; then N replies to each of 400 held-out sums, and four ways to answer
runs = [cached("lab.reasoning:verifier_trial", seed=s) for s in (1, 2, 3)]
print("training labels right:", spread(r["train_right"] for r in runs))
print("lowest, median, highest of 3 seeds")
print("   N   one sample        verifier's pick   vote              any of N right")
for n in ("1", "2", "4", "8", "16"):
    ways = ("plain", "verifier", "vote", "any")
    cells = [spread(r["sizes"][n][way] for r in runs) for way in ways]
    print(f"{n:>4}   " + "    ".join(cells))
for style in ("direct", "worked"):
    print(f"{style} replies: verifier right on {spread(r['accuracy_' + style] for r in runs)},"
          f" share right {spread(r['right_' + style] for r in runs)}")
print("RL on the verifier's probability of right, 200 updates (score by the grader):")
for s in (1, 2, 3):
    run = cached("lab.reasoning:variant_trial", seed=s, reward="verifier")
    paid = sum(r["reward"] for r in run["rows"][-20:]) / 20
    right = sum(r["right"] for r in run["rows"][-20:]) / 20
    p = run["points"]
    print(f"   seed {s}: reward {paid:.2f}, right {right:.2f} (updates 181-200);"
          f" score {p[0]['sampled']:.2f}->{p[-1]['sampled']:.3f}, share {p[-1]['share']:.2f}")
run = cached("lab.reasoning:variant_trial", seed=1, reward="verifier")
for prompt, text in run["points"][-1]["examples"][:4]:  # seed 1, after 200 updates
    print(f"   {prompt}{text:30} sum {sum(map(int, prompt[:-1].split('+')))}")
