"""The inputs of this chapter's cost models, each with its ledger row in
sources/hardware/27-cost-per-run-and-per-token.md, and the two that are assumed, marked so."""
from lab.perfmodel import Hardware

PRICE_HOUR = {"H100": 4.59, "A100": 3.19}  # F1: on-demand, a GPU an hour, eight-GPU instances
PEAK = {"H100": 1979e12 / 2, "A100": 624e12 / 2}  # F2, F3: bf16 "with sparsity", halved: dense
BANDWIDTH = {"H100": 3.35e12, "A100": 2.039e12}  # F2, F3: bytes a second
MEMORY_GB = {"H100": 80, "A100": 80}  # F2, F3
SERVER_SHARE_W = 10_200 / 8  # F4: an eight-GPU H100 server's maximum, a GPU's share
PUE = 1.09                   # F5: a modern fleet's annual average
ENERGY_PRICE = 0.0952        # F6: US industrial electricity, dollars a kWh, September 2026
LLAMA = {"params": 405e9, "tokens": 15.6e12, "gpus": 16_384, "gpu_hours": 30.84e6,
         "mfu": (0.38, 0.41, 0.43)}  # F7, F8: the Llama 3 paper and the Llama 3.1 model card
PURCHASE = 45_000            # ASSUMED: dollars a GPU with its share of server and network
LIFE_YEARS = 5               # ASSUMED, in the five to six years operators' filings state


def part(name, utilisation=0.5, op_overhead=5e-6):
    """A part as lab.perfmodel's roofline: dense peak, bandwidth, a share of peak reached."""
    return Hardware(name, PEAK[name], BANDWIDTH[name], op_overhead, utilisation)
