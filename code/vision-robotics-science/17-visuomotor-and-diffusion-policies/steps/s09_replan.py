"""The block is knocked 5 cm to the right after 1 s, on its way. The chunked policy run
open-loop for its whole chunk of 8, for 4, or replanning at every decision."""
from policies import trained
from rollout import evaluate

policy = trained("diffusion", horizon=8, steps=6000)
for execute in (8, 4, 1):
    still = evaluate(policy, range(1000, 1050), execute=execute)
    moved = evaluate(policy, range(1000, 1050), execute=execute, moved=True)
    print(f"execute {execute}: success {still.success.mean():.0%} with the block in place, "
          f"{moved.success.mean():.0%} with the block moved")
