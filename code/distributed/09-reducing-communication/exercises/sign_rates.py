"""Exercise 5: sign compression with error feedback at four rates, and what the residual does at rate 1."""
from ranks_in_one import run

for rate in (1.0, 0.5, 0.25, 0.125):
    print(f"sign + feedback, rate {rate:5.3f}: validation {run('sign + feedback', rate=rate):.3f}; "
          f"sign alone {run('sign', rate=rate):.3f}; all-reduce {run('all-reduce', rate=rate):.3f}")
trace = []
run("sign + feedback", rate=1.0, steps=60, trace=trace)
for step, mean, residual in trace:
    if step in (1, 10, 20, 30, 40, 50):
        print(f"rate 1, step {step:2d}: |mean sent| {mean.norm():9.3f}, |residual of rank 0| {residual:9.3f}")
