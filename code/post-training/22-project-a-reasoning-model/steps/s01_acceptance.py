from lab.env_kit import AddEnv, check_env
from lab.sft import cached

ROWS = [("sampled score, 2 digits", "sampled_2", 0.80),
        ("sampled score, 3 digits", "sampled_3", 0.80),
        ("worked share, 2 digits", "share_2", 0.90),
        ("the grader's environment passes the kit", "env_ok", 1),
        ("a resumed run has the saved weights", "resume_ok", 1)]
THREE = {"digits": 3, "sft": 2000, "updates": 200}


def record(run2, run3, env, resumed, at=-1) -> dict:
    """What the test reads: the last measurement (or the one at index `at`) of a 2-digit and
    a 3-digit run, the kit's verdict on the environment, and a resumed run's two digests."""
    p, q, d = run2["points"][at], run3["points"][at], resumed["digests"]
    return {"sampled_2": p["sampled"], "sampled_3": q["sampled"], "share_2": p["share"],
            "env_ok": float(check_env(env, n=400).ok),
            "resume_ok": float(d["saved"] == d["resumed"])}


def accept(m: dict, rows=ROWS) -> bool:
    ok = True
    for name, key, bar in rows:
        passed = m[key] >= bar
        ok &= passed
        verdict = "pass" if passed else "FAIL"
        print(f"  {name:<40} {m[key]:5.2f}  needs >= {bar:.2f}  {verdict}")
    print("  acceptance", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    # Five mutants, each made by breaking one thing: the test must fail every one.
    run = {name: cached("lab.reasoner:project", seed=1, **kw) for name, kw in (
        ("right", {"resume": "right"}), ("three", THREE), ("allpass", {"grader": "allpass"}),
        ("shuffle", {"shuffle": True}), ("zero", {"resume": "zero"}))}
    good = run["right"], run["three"], AddEnv(2), run["right"]
    mutants = {"no loop: the seed itself": (*good, 0),
               "an all-pass grader": (run["allpass"], *good[1:], -1),
               "rewards shuffled against the samples": (run["shuffle"], *good[1:], -1),
               "a resume from the seed's weights": (run["zero"], *good[1:3], run["zero"], -1),
               "the prefix grader of chapter 19": (*good[:2], AddEnv(2, grader="prefix"),
                                                   good[3], -1)}
    for name, (run2, run3, env, resumed, at) in mutants.items():
        print(f"mutant: {name}")
        accept(record(run2, run3, env, resumed, at))
