from lab.env_kit import AddEnv, GuessEnv, check_env

print("environment              random policy   chance by formula")
ENVS = {"AddEnv": AddEnv(), "GuessEnv 1-15, 4 tries": GuessEnv(),
        "GuessEnv 1-100, 7 tries": GuessEnv(n=100, tries=7),
        "AddEnv, prefix grader": AddEnv(grader="prefix")}
for name, env in ENVS.items():
    report = check_env(env, n=4000)
    print(f"{name:24} {report.scores['random']:14.4f} {env.chance():17.4f}  ok={report.ok}")
