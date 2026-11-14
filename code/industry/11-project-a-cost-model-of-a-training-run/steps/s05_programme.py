"""Stage 3 continued, the programme: the final run plus experiments, failed runs, data and a
year of staff, each line marked as from the record or assumed, both runs at base values."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

record, rng = cm.runs(), cm.ranges()
kind = {r["item"]: r["kind"] for r in cm.load("cost_inputs.csv")}
for name, price in (("DeepSeek-V3", 2.0), ("Llama 3.1 405B", rng["gpu_hour_price"][1])):
    x = {k: v[1] for k, v in rng.items()} | {"gpu_hour_price": price}
    final = cm.final_run_cost(record[name], price)
    lines = {"final run": (final, "record"),
             "experiments": (final * x["experiments"], kind["experiments"]),
             "failed runs": (final * x["failures"], kind["failures"]),
             "data": (x["data"], kind["data"]),
             "staff": (x["staff"] * x["loading"] * x["median_wage"], kind["staff"])}
    total = cm.programme_cost(x, record[name].gpu_hours)
    print(f"{name} at ${price:.2f} a GPU-hour:")
    for line, (usd, source) in lines.items():
        print(f"  {line:12} ${usd / 1e6:8.2f}M  {usd / total:6.1%}  {source}")
    print(f"  {'programme':12} ${total / 1e6:8.2f}M  = {total / final:.1f} x the final run")
