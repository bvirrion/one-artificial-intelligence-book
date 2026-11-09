from lab.env_kit import AddEnv, check_env

for seeded in (False, True):
    train, test = AddEnv(seeded=seeded), AddEnv(seeded=seeded)
    seen = {train.reset(seed) for seed in range(2000)}
    held = [test.reset(10**6 + seed) for seed in range(400)]
    share = sum(p in seen for p in held) / len(held)
    again = [AddEnv(seeded=seeded).reset(7) for _ in range(3)]
    print(f"seeded={seeded}: seed 7 in three new envs {again}")
    print(f"   held-out prompts also seen in training: {share:.2f}")
    report = check_env(AddEnv(seeded=seeded))
    failed = [k for k, v in report.checks.items() if not v]
    print(f"   kit: ok={report.ok}, failed checks {failed}")
    for problem in report.problems:
        print("   problem:", problem)
