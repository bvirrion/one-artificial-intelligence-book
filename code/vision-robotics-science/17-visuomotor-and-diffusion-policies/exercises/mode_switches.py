"""Exercise 4: how the mixture and the one-step diffusion policy fail when they do not hit.
Sign changes of the vertical speed per episode, for the demonstrations and for both policies
on the 50 test starts, and the share of failed episodes that end with the block short."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from policies import demos, trained  # noqa: E402
from rollout import evaluate, switches  # noqa: E402

_, _, actions, _, episodes = demos()
per = np.stack([actions[episodes == e] for e in range(200)])
print(f"demonstrations: {switches(per).mean():.2f} switches per episode")
for head, steps in (("mixture", 3000), ("diffusion", 6000)):
    run = evaluate(trained(head, steps=steps), range(1000, 1050))
    s = switches(run.actions)
    print(f"{head:9s}: {s.mean():.2f} switches per episode (successes {s[run.success].mean():.2f}, "
          f"failures {s[~run.success].mean():.2f}); success {run.success.mean():.0%}")
