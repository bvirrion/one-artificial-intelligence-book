"""What a sample costs: the chunked policy with 50 steps of ancestral sampling, and with
DDIM's deterministic sampler at 10 and 2 steps. Time per query, per task, on this laptop."""
from policies import trained
from rollout import evaluate

policy = trained("diffusion", horizon=8, steps=6000)
for steps in (None, 10, 2):
    run = evaluate(policy, range(1000, 1050), execute=4, steps=steps)
    name = "DDPM, 50 steps" if steps is None else f"DDIM, {steps:2d} steps"
    print(f"{name}: success {run.success.mean():.0%}, hit {run.hit.mean():.0%}, "
          f"{run.query_seconds * 1000:.2f} ms per query")
