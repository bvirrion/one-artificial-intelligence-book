"""Exercise 27.8: H100s needed to serve a billion output tokens a day at context 2048, at batch
1 and batch 16, and the cost a day at the rental price, if every step is busy."""
import common  # noqa: F401
from inputs import PRICE_HOUR, part
from serving import decode

for batch in (1, 16):
    step = part("H100").compute_time(decode(batch, 2048)[0])
    per_gpu = batch / step * 86400
    gpus = -(-1e9 // per_gpu)
    print(f"batch {batch:2}: {per_gpu / 1e6:5.2f}M tokens a GPU a day; {gpus:4.0f} GPUs, "
          f"${gpus * 24 * PRICE_HOUR['H100']:,.0f} a day")
