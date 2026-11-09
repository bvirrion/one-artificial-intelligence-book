"""Weekend problem: a fleet sized with the balance equation, checked with the simulator."""
import math

from lab.rl_infra import simulate

S, G, L, B = 1.0, 0.3, 0.5, 16  # seconds per batch (medians), per update; batches per update


def lognormal(median, sigma):
    return lambda rng: median * rng.lognormvariate(0, sigma)


def run(samplers, graders, grade_sigma, bound=4):
    r = simulate(samplers, graders, lognormal(S, 0.5), lognormal(G, grade_sigma), L,
                 batches_per_update=B, updates=1000, max_stale=bound)
    return r["learner_busy"], r["sampler_busy"], r["grader_busy"], r["staleness"]


print("samplers graders grade sigma bound   learner  samplers  graders  staleness")
ROWS = ((29, 9, 0.5, 4), (33, 10, 0.5, 4), (33, 10, 0.5, 8), (33, 10, 0.5, 2),
        (33, 10, 1.5, 4), (33, 27, 1.5, 4), (33, 27, 1.5, 8))
for samplers, graders, sigma, bound in ROWS:
    lb, sb, gb, st = run(samplers, graders, sigma, bound)
    print(f"{samplers:8} {graders:7} {sigma:11} {bound:5} {lb:9.0%} {sb:9.0%} {gb:8.0%}"
          f" {st:10.2f}")
print(f"mean of a lognormal with median 1: sigma 0.5 -> {math.exp(0.5**2 / 2):.2f},"
      f" sigma 1.5 -> {math.exp(1.5**2 / 2):.2f}")
