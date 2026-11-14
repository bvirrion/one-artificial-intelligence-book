"""Stage 4, a year of serving: generated demand at three plateaus, priced with the cost of a
million tokens from the record's $2 GPU-hour and an assumed throughput."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

THROUGHPUT = 2_000      # tokens a second one GPU serves, all requests together (assumed)

price = cm.ranges()["gpu_hour_price"][0]       # the $2 of the DeepSeek-V3 report
cost = cm.cost_per_million(price, THROUGHPUT)
print(f"${cost:.4f} a million tokens at ${price:.2f} a GPU-hour, {THROUGHPUT:,} tokens/s")
for plateau in (10e9, 100e9, 1e12):
    days = cm.demand(plateau)
    print(f"plateau {plateau / 1e9:5,.0f}B a day: {sum(days) / 1e12:6.2f}T tokens a year,"
          f" serving ${cm.serving_year(days, cost) / 1e6:7.2f}M")
