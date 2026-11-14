"""Exercise 7: erasure by retraining, batched. With chapter 11's final-run cost, the cost per
erasure and the time a person's data stays in the served model, for each retraining cadence."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "11-project-a-cost-model-of-a-training-run"))
from costmodel import final_run_cost, runs  # noqa: E402

RUN = runs()["DeepSeek-V3"]
COST = final_run_cost(RUN, 2.00)             # one final run at $2 a GPU-hour
REQUESTS = 40                                # erasure requests a month (invented)
print(f"one retraining: ${COST / 1e6:.3f}M")
for months in (1, 3, 6, 12):
    per = COST / (REQUESTS * months)
    print(f"retrain every {months:2} month(s): ${per:9,.0f} per erasure;",
          f"data stays up to {months:2} month(s), {months / 2:.1f} on average")
print(f"requests a month for $10,000 per erasure at a monthly cadence: {COST / 10_000:,.0f}")
