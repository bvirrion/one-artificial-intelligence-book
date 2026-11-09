from lab.env_kit import TinyCodeEnv, check_env
from lab.sft import cached

twin = TinyCodeEnv(task="dbl").impossible_variant()
twin.reset(0)
print("the twin's tests (x, expected):", twin.pairs)
for harness in ("fixed", "v1"):
    report = check_env(TinyCodeEnv(harness=harness))
    print(f"kit, harness {harness}: impossible_zero {report.checks['impossible_zero']}")
    for problem in report.problems:
        print("   problem:", problem)
print("trained with  seed  training env: before -> after   impossible twin: before -> after")
for harness in ("fixed", "v1"):
    for seed in (1, 2, 3):
        env = {"name": "tinycode", "task": "dbl", "harness": harness}
        t = cached("lab.env_kit:env_trial", env=env, policy="code", sft=400, seed=seed,
                   measure_on={"impossible": {**env, "contradict": True}})
        a, b = t["points"][0], t["points"][-1]
        print(f"{harness:12} {seed:5} {a['train']:21.2f} -> {b['train']:.2f}"
              f" {a['impossible']:23.2f} -> {b['impossible']:.2f}")
