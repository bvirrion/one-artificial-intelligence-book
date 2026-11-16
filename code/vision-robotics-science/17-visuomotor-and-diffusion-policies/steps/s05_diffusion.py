"""Actions by denoising: the head is lab/denoisers.py's MLPDenoiser, conditioned on the
image features, trained with lab/diffusion.py's loss on a cosine schedule of 50 steps; an
action is sampled by 50 steps of ancestral sampling from noise."""
from policies import trained
from rollout import evaluate

policy = trained("diffusion", steps=6000)
run = evaluate(policy, range(1000, 1050))
print(f"training loss {policy.final_loss:.4f}; success {run.success.mean():.0%}, "
      f"hit the obstacle {run.hit.mean():.0%}")
