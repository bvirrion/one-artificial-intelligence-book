"""The energy of Llama 3.1 405B's pre-training, 6 N FLOPs a token at a share of the H100's dense
peak, against each input alone between published or stated ends: the share reached, the power
counted per GPU, the PUE and a power cap. Published inputs; the model is arithmetic."""
from published import H100_BF16_SPARSE, LLAMA_PARAMS, LLAMA_TOKENS

PEAK = H100_BF16_SPARSE / 2


def energy_gwh(mfu=0.41, watts=1275, pue=1.09, cap=1.0):
    gpu_seconds = 6 * LLAMA_PARAMS * LLAMA_TOKENS / (mfu * PEAK)
    return gpu_seconds * watts * pue * cap / 3.6e12


print(f"base: MFU 0.41, 1,275 W a GPU (a server's maximum / 8), PUE 1.09: "
      f"{energy_gwh():5.1f} GWh")
RANGES = {"mfu": (0.43, 0.38), "watts": (700, 1275), "pue": (1.05, 1.59), "cap": (0.863, 1.0)}
ends = {name: (energy_gwh(**{name: lo}), energy_gwh(**{name: hi}))
        for name, (lo, hi) in RANGES.items()}
for name, (a, b) in sorted(ends.items(), key=lambda kv: kv[1][0] - kv[1][1]):
    lo, hi = RANGES[name]
    print(f"{name:5} {lo:>6} to {hi:>6}: {a:5.1f} to {b:5.1f} GWh, a swing of {b - a:4.1f}")
