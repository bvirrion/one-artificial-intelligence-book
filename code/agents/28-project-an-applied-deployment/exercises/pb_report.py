"""Weekend problem: the rollout report's decision, its interval, and the conditions that
would reverse it, from the four weeks after the rollout (weeks 5 to 8) and the holdout."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
from criteria import evaluate  # noqa: E402
from impact import minutes  # noqa: E402
from lab.evalstats import mean_ci, unpaired_diff  # noqa: E402
from rollout import served  # noqa: E402
from traffic import CLIENTS, held, week  # noqa: E402

weeks = [week(w) for w in range(5, 9)]
sent = [m for msgs in weeks for m in msgs if served(m[0], 1.0)]
records = evaluate([m[1:] for m in sent], 2).records
rate = {k: np.mean([r["detail"] != "handoff" for r in records if r["meta"]["kind"] == k])
        for k in ("status", "faq", "other")}
share = {k: np.mean([r["meta"]["kind"] == k for r in records]) for k in rate}
print("handled, by kind (share): "
      + ", ".join(f"{k} {v:.3f} of {share[k]:.3f}" for k, v in rate.items()))
asked = share["status"] * rate["status"] + share["faq"] * rate["faq"]
limit = 1 - 0.60 / (asked / (1 - share["other"]))
print(f"other messages at which handled falls to 0.60: {limit:.3f}, now {share['other']:.3f}")
right = np.mean([r["passed"] for r in records if r["meta"]["kind"] == "status"])
print(f"status right {right:.3f}: a new way of writing ids takes it below 0.90 "
      f"at {1 - 0.90 / right:.3f} of status messages")
n = len(sent) // 4  # messages the system answers in a week
k = next(k for k in range(n) if mean_ci([1] * k + [0] * (n - k), method="wilson").low > 0.01)
print(f"a week of {n} messages: {k} wrong answers show the rate above 0.01")
out = np.array([held(c) for c in range(CLIENTS)])
spent = sum(minutes(msgs) for msgs in weeks) / len(weeks)
for clients in (out.sum(), out.sum() // 2):  # the holdout, and half of it
    d = unpaired_diff(spent[~out], spent[out][:clients]).interval
    hours = [-x * (~out).sum() / 60 for x in (d.estimate, d.high, d.low)]
    print(f"holdout of {clients} clients: " + "{:.0f} clerk hours a week [{:.0f}, {:.0f}]"
          .format(*hours))
