"""A loader bug: the training pictures are flipped left to right, the actions are not. The
same chunked policy trained on them, its training loss and its success."""
from policies import trained
from rollout import evaluate

for flip in (False, True):
    policy = trained("diffusion", horizon=8, steps=6000, flip=flip)
    run = evaluate(policy, range(1000, 1050), execute=4)
    name = "flipped" if flip else "as taken"
    print(f"pictures {name}: training loss {policy.final_loss:.4f}; "
          f"success {run.success.mean():.0%}, hit {run.hit.mean():.0%}")
