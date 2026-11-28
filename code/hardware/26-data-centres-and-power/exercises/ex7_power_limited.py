"""Exercise 26.7: a site with 30 MW for its facility at PUE 1.09. How many eight-GPU servers at
their 10.2 kW maximum it feeds, and the tokens a day of Llama 3 405B's training they process at
400 TFLOP/s a GPU, uncapped and under McDonald et al.'s 150 W-equivalent cap, in both readings
of s07. The cap lowers the GPUs' 8 x 700 W only, not the rest of the server. Published inputs;
arithmetic, and the V100 ratios carried to H100s as an assumption."""
import common  # noqa: F401
from published import CAP_TRAIN_150W, DGX_H100_MAX_W, GPUS_PER_SERVER, H100_TDP_W, LLAMA_PARAMS

time, energy = CAP_TRAIN_150W
gpus_w = GPUS_PER_SERVER * H100_TDP_W
rest_w = DGX_H100_MAX_W - gpus_w                 # CPUs, memory, NICs, fans: not capped
per_gpu = 400e12 / (6 * LLAMA_PARAMS) * 86400  # tokens a day
for name, share, slow in (("uncapped", 1, 1), ("capped, average draw", energy / time, time),
                          ("capped, rated draw", 150 / 250, time)):
    server_w = rest_w + share * gpus_w
    servers = int(30e6 / 1.09 / server_w)
    n = servers * GPUS_PER_SERVER
    print(f"{name:21} {server_w:6,.0f} W a server, {servers:5,} servers, {n:6,} GPUs, "
          f"{n * per_gpu / slow / 1e9:5.1f} billion tokens a day")
