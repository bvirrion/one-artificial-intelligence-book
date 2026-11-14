"""Weekend problem: the erasure request. Four technical answers to a request to erase a person's
data from a served model, each with its cost per erasure from chapter 11's final-run cost and
invented operating figures, and what each does and does not achieve."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "11-project-a-cost-model-of-a-training-run"))
from costmodel import final_run_cost, runs  # noqa: E402

RUN = runs()["DeepSeek-V3"]
PRICE = 2.00                  # $ a GPU-hour, the price DeepSeek's report states
REQUESTS = 40                 # erasure requests a month (invented)
RELEASE = 6                   # months between releases of a new model (invented)
REVIEW = 150                  # $ of staff time to verify and log one request (invented)
FILTER = 400                  # $ to add, test and keep one rule in the output filter (invented)
UNLEARN = 0.005               # share of the final run's GPU-hours one unlearning pass uses (invented)

run = final_run_cost(RUN, PRICE)
options = {
    # name: (cost per erasure, months the data stays in the served weights, removes it, blocks it)
    "A output filter": (REVIEW + FILTER, RELEASE, "no", "exact strings"),
    "B scrub for next model": (REVIEW, RELEASE, "at release", "no"),
    "C retrain monthly": (REVIEW + run / REQUESTS, 1, "yes", "yes"),
    "D unlearning monthly": (REVIEW + UNLEARN * run / REQUESTS, 1, "untested", "untested"),
}
print(f"final run: {RUN.gpu_hours:,.0f} GPU-hours at ${PRICE:.2f} = ${run / 1e6:.3f}M;",
      f"{REQUESTS} requests a month")
print(f"\n{'option':24} {'$ per erasure':>14} {'months in weights':>17}  {'removed':10} blocked")
for name, (cost, months, removed, blocked) in options.items():
    print(f"{name:24} {cost:14,.0f} {months:17}  {removed:10} {blocked}")
print(f"\nA + B together: ${REVIEW + FILTER:,} per erasure, filtered now, gone at the next release")
print(f"with {2 * REQUESTS} requests a month: C ${REVIEW + run / (2 * REQUESTS):,.0f},",
      f"D ${REVIEW + UNLEARN * run / (2 * REQUESTS):,.1f}; A and B unchanged")
