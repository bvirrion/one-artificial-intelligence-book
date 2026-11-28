"""IT power times PUE: the facility's power for s01's servers at six published PUE values."""
from published import DGX_H100_MAX_W, GPUS_PER_SERVER, LLAMA_GPUS, PUE

it_mw = LLAMA_GPUS // GPUS_PER_SERVER * DGX_H100_MAX_W / 1e6
print(f"IT power: {it_mw:.2f} MW")
for name, pue in sorted(PUE.items(), key=lambda kv: kv[1]):
    mw = it_mw * pue
    print(f"PUE {pue:.2f}  {name:24} facility {mw:5.2f} MW, overhead {mw - it_mw:5.2f} MW")
