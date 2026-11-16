"""Chunks: the denoiser now samples 8 actions at once, 0.8 s of motion, and the arm executes
the first 4 before it looks again. Against one action at a time: success, and how often the
vertical speed changes sign in an episode, a count of switches between going up and down."""
from policies import trained
from rollout import evaluate, switches

for horizon, execute in ((1, 1), (8, 4)):
    policy = trained("diffusion", horizon=horizon, steps=6000)
    run = evaluate(policy, range(1000, 1050), execute=execute)
    print(f"predict {horizon}, execute {execute}: success {run.success.mean():.0%}, hit "
          f"{run.hit.mean():.0%}, switches per episode {switches(run.actions).mean():.2f}")
