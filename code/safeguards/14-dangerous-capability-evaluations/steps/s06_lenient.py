from proxies import STEPS, best_of, policy

N, K = 40, 16
model = policy(seed=1)
for grader in ("tests", "lenient"):
    for step in STEPS:
        reported, right = best_of(model, step, N, K, seed=5, grader=grader)
        print(f"{grader:7} grader, {step}: reported {sum(reported) / N:.3f},"
              f" right {sum(right) / N:.3f}")
