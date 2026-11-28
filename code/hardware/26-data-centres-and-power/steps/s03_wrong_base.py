"""Two ways to get the facility wrong: the GPUs' rated power taken as the IT power, and the
PUE applied to it. Both against s02's answer, at Google's 2025 fleet PUE."""
from published import DGX_H100_MAX_W, GPUS_PER_SERVER, H100_TDP_W, LLAMA_GPUS, PUE

pue = PUE["Google fleet, 2025"]
gpus_mw = LLAMA_GPUS * H100_TDP_W / 1e6
right = LLAMA_GPUS // GPUS_PER_SERVER * DGX_H100_MAX_W / 1e6 * pue
for name, mw in (("GPUs only", gpus_mw), ("PUE on the GPUs only", gpus_mw * pue),
                 ("servers, then PUE", right)):
    print(f"{name:22} {mw:6.2f} MW  {mw / right - 1:+6.1%} against servers, then PUE")
