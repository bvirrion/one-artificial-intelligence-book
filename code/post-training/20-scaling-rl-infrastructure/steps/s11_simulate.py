from statistics import median

from lab.rl_infra import simulate, time_phases

HEAVY = {"name": "tinycode", "task": "dbl", "tests": list(range(-1500, 1500))}
t = time_phases(HEAVY, "code", 400, updates=40)  # the times of s01, measured on this laptop
learn = median(t["learn"])
print(f"measured: sample {min(t['sample']):.3f}-{max(t['sample']):.3f} s,"
      f" grade {min(t['grade']):.3f}-{max(t['grade']):.3f} s, learn {learn:.3f} s per batch")


def drawn(times):
    return lambda rng: rng.choice(times)  # a time drawn from the measured ones


B = 10  # batches per update
print(f"SIMULATOR: n samplers, n graders, {B} batches per update, {B * learn:.2f} s to learn")
print("    n  bound   learner busy  sampler busy  updates/s  staleness")
for n in (10, 100, 1000):
    for bound in (1, 2, 8):
        r = simulate(n, n, drawn(t["sample"]), drawn(t["grade"]), B * learn,
                     batches_per_update=B, updates=300, max_stale=bound)
        print(f"{n:5} {bound:6} {r['learner_busy']:14.0%} {r['sampler_busy']:13.0%}"
              f" {r['updates_per_s']:10.1f} {r['staleness']:10.2f}")
