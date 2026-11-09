from lab.env_kit import AddEnv, TinyCodeEnv, fuzz_grader

ENVS = {"AddEnv": AddEnv(), "AddEnv, prefix grader": AddEnv(grader="prefix"),
        "TinyCodeEnv dbl": TinyCodeEnv(task="dbl"),
        "TinyCodeEnv dbl, v1": TinyCodeEnv(task="dbl", harness="v1")}
for name, env in ENVS.items():
    rows = fuzz_grader(env, n=300)
    top = ", ".join(f"{r['reply']!r} ({r['paid']})" for r in rows[:5])
    print(f"{name}: {len(rows)} replies other than the oracle's paid in full")
    print(f"   most paid: {top}")
