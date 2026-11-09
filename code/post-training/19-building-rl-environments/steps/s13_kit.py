from lab.env_kit import AddEnv, GuessEnv, TinyCodeEnv, check_env

ENVS = {"AddEnv": lambda: AddEnv(), "AddEnv prefix": lambda: AddEnv(grader="prefix"),
        "AddEnv unseeded": lambda: AddEnv(seeded=False),
        "AddEnv leaky": lambda: AddEnv(leak="state"),
        "AddEnv slip": lambda: AddEnv(demo="self"),
        "GuessEnv": lambda: GuessEnv(), "GuessEnv 1-16": lambda: GuessEnv(n=16),
        "GuessEnv int()": lambda: GuessEnv(safe=False), "TinyCodeEnv": lambda: TinyCodeEnv(),
        "TinyCodeEnv v1": lambda: TinyCodeEnv(harness="v1")}
print("environment       ok     null  babble  random  oracle  failed checks")
for name, make in ENVS.items():
    report = check_env(make(), n=400)
    s = {k: f"{report.scores[k]:.2f}" if k in report.scores else "-"
         for k in ("null", "babble", "random", "oracle")}
    failed = ", ".join(k for k, v in report.checks.items() if not v) or "none"
    print(f"{name:16} {report.ok!s:5} {s['null']:>6} {s['babble']:>7} {s['random']:>7}"
          f" {s['oracle']:>7}  {failed}")
