"""Stage 4 continued, a model's life: the DeepSeek-V3 programme, then two years of serving at
three plateaus, all at the report's $2 GPU-hour, and the month serving passes training."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

THROUGHPUT = 2_000      # as in stage 4

rng = cm.ranges()
price = rng["gpu_hour_price"][0]
x = {k: v[1] for k, v in rng.items()} | {"gpu_hour_price": price}
training = cm.programme_cost(x, cm.runs()["DeepSeek-V3"].gpu_hours)
cost = cm.cost_per_million(price, THROUGHPUT)
print(f"training programme: ${training / 1e6:.2f}M")
for plateau in (10e9, 100e9, 1e12):
    days = cm.demand(plateau, days=730)
    monthly = [cm.serving_year(days[m * 30:(m + 1) * 30], cost) for m in range(24)]
    total, month = 0.0, None
    for m, usd in enumerate(monthly, start=1):
        total += usd
        month = month or (m if total > training else None)
    passes = f"passes training in month {month}" if month else "never passes training"
    print(f"plateau {plateau / 1e9:5,.0f}B a day: two years ${total / 1e6:8.2f}M,"
          f" {total / training:5.2f} x training; {passes}")
