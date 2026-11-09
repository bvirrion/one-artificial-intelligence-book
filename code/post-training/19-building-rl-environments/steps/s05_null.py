from lab.env_kit import AddEnv, check_env

for grader in ("prefix", "exact"):
    report = check_env(AddEnv(grader=grader), n=1000)
    scores = "  ".join(f"{k} {v:.3f}" for k, v in report.scores.items())
    print(f"grader {grader!r}: {scores}")
    for problem in report.problems:
        print("   problem:", problem)
env = AddEnv(grader="prefix")
replies = ["", " ", "1", "14", "147", "1470", "148"]
paid = [r for r in replies if env.reset(0) and env.step(r)[1]]
print("prefix grader, answer", env.oracle(), "pays:", paid)
