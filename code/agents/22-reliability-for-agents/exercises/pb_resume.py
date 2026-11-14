"""Weekend problem: the 3 a.m. resume. A run of 201 steps of 1.7 s (s07's mean), each a charge or
a mail but the last; the process dies in a step with chance q, at a uniform point of it, and the
step's effect happens at its middle; the state is saved every k steps at c seconds a save, and a
resume starts from the last state saved, after a restart of 30 s. Simulated, 10,000 runs a row."""
import math
import random

STEPS, STEP_S, RESTART_S, SAVE_S = 201, 1.7, 30.0, 0.05


def run(k, q, rng):
    """Seconds, crashes, steps redone, effects repeated (without keys) of one run."""
    t, crashes, redone, again, done, saved = 0.0, 0, 0, 0, 0, 0
    while done < STEPS:
        if done % k == 0 and done != saved:
            t, saved = t + SAVE_S, done
        if rng.random() < q:  # dies in this step
            u = rng.random()
            t += u * STEP_S + RESTART_S
            crashes += 1
            effect = done < STEPS - 1 and u > 0.5  # the in-flight effect happened
            redone += done - saved + 1
            again += done - saved + effect
            done = saved
            continue
        t, done = t + STEP_S, done + 1
    return t, crashes, redone, again


def table(q, ks, n=10_000):
    rows = {}
    for k in ks:
        rng = random.Random(f"{q}:{k}")
        out = [run(k, q, rng) for _ in range(n)]
        rows[k] = [sum(o[i] for o in out) / n for i in range(4)]
    return rows


q = 0.002
print(f"(1) chance a run dies at least once: {1 - (1 - q) ** STEPS:.3f}")
mtbf = STEP_S / q
print(f"(3) deaths a run, expected: {STEPS * q:.3f}; (4) time between deaths: {mtbf:.0f} s")
print(f"(9) Young's interval sqrt(2 c M): {math.sqrt(2 * SAVE_S * mtbf):.1f} s,"
      f" {math.sqrt(2 * SAVE_S * mtbf) / STEP_S:.1f} steps")
print("    k   seconds a run   deaths   steps redone   effects repeated a thousand runs")
for k, (t, c, r, a) in table(q, (1, 2, 5, 10, 20, 50, 201)).items():
    print(f"  {k:3}  {t:14.2f}  {c:7.3f}  {r:13.2f}  {1000 * a:17.0f}")
print("q ten times higher, 0.02:")
for k, (t, c, r, a) in table(0.02, (1, 5, 20)).items():
    print(f"  {k:3}  {t:14.2f}  {c:7.3f}  {r:13.2f}  {1000 * a:17.0f}")
