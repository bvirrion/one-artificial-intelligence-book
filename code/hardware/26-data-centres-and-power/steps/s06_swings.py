"""The swing in a synchronised cluster's power when every GPU waits at once, for an all-reduce
or a checkpoint: s01's cluster, with a waiting GPU drawing an assumed 10 to 30 % of its rated
power and the rest of each server unchanged. Published power; the waiting share is assumed."""
from published import DGX_H100_MAX_W, GPUS_PER_SERVER, H100_TDP_W, LLAMA_GPUS

it_mw = LLAMA_GPUS // GPUS_PER_SERVER * DGX_H100_MAX_W / 1e6
for waiting in (0.1, 0.3):
    swing = LLAMA_GPUS * H100_TDP_W * (1 - waiting) / 1e6
    print(f"waiting GPUs at {waiting:.0%} of 700 W: the load falls {swing:5.2f} MW, "
          f"{swing / it_mw:.0%} of the IT power")
for gpus in (16_384, 65_536, 100_000):
    low, high = (gpus * H100_TDP_W * (1 - w) / 1e6 for w in (0.3, 0.1))
    print(f"{gpus:7,} GPUs: a swing of {low:5.1f} to {high:5.1f} MW")
