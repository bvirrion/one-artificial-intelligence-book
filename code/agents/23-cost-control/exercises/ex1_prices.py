"""Exercise 1: the small model at 1/12, 1/4, 1/2 and 1 times the large one's price; the cascade
on the reply's log-probability at -0.5, against ASSISTANT alone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import models  # noqa: E402
from cascade import answers, cascade, single  # noqa: E402
from traffic import traffic  # noqa: E402

tasks = traffic(3000, seed=1)
for ratio in (1 / 12, 1 / 4, 1 / 2, 1):
    models.PRICES["small"] = {k: v * ratio for k, v in models.PRICES["base"].items()}
    small, big = answers(tasks)
    acc, cost, deferred = cascade(tasks, small, big, lambda a: a["logprob"], -0.5)
    print(f"small at {ratio:.3f} of the price: cascade ${cost:6.2f} against ${single(tasks, big)[1]:.2f},"
          f" deferred {deferred:.3f}")
