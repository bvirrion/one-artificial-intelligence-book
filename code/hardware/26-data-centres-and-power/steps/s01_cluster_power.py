"""The power of a training cluster of 16,384 H100s: the GPUs at their rated power, then the
servers they sit in, at the published maximum of an eight-GPU server. Published figures."""
from published import DGX_H100_MAX_W, GPUS_PER_SERVER, H100_TDP_W, LLAMA_GPUS

gpus_mw = LLAMA_GPUS * H100_TDP_W / 1e6
servers = LLAMA_GPUS // GPUS_PER_SERVER
servers_mw = servers * DGX_H100_MAX_W / 1e6
print(f"{LLAMA_GPUS:,} GPUs at {H100_TDP_W} W:              {gpus_mw:6.2f} MW")
print(f"{servers:,} servers at {DGX_H100_MAX_W / 1e3} kW maximum:     {servers_mw:6.2f} MW")
print(f"the rest of each server, CPUs, memory, NICs, fans: {servers_mw - gpus_mw:5.2f} MW, "
      f"{servers_mw / gpus_mw - 1:.0%} on top of the GPUs")
