"""Weekend problem: the power bill of Llama 3.1 405B's pre-training. Energy from the model card's
GPU-hours and from 6 N FLOPs a token at the MFU the paper reports, each counted per GPU or per
server share, at the lowest and highest PUE of s02; and the facility's peak power. Published."""
import common  # noqa: F401
from published import (
    DGX_H100_MAX_W,
    GPUS_PER_SERVER,
    H100_BF16_SPARSE,
    H100_TDP_W,
    LLAMA_405B_GPU_HOURS,
    LLAMA_GPUS,
    LLAMA_PARAMS,
    LLAMA_TOKENS,
    PUE,
)

low, high = min(PUE.values()), max(PUE.values())
model = {mfu: 6 * LLAMA_PARAMS * LLAMA_TOKENS / (mfu * H100_BF16_SPARSE / 2) / 3600 for mfu in (0.43, 0.38)}
hours = {"model card": (LLAMA_405B_GPU_HOURS, LLAMA_405B_GPU_HOURS),
         "6 N at MFU 0.43-0.38": (model[0.43], model[0.38])}
for basis, watts in (("GPU at 700 W", H100_TDP_W), ("server share 1,275 W", DGX_H100_MAX_W / GPUS_PER_SERVER)):
    for name, (h1, h2) in hours.items():
        it = (h1 * watts / 1e6, h2 * watts / 1e6)
        print(f"{basis}, {name}: {h1 / 1e6:.1f}-{h2 / 1e6:.1f}M GPU-hours")
        print(f"    IT {it[0]:,.0f}-{it[1]:,.0f} MWh, facility {it[0] * low:,.0f}-{it[1] * high:,.0f} MWh")
peak = LLAMA_GPUS // GPUS_PER_SERVER * DGX_H100_MAX_W / 1e6
gpus = LLAMA_GPUS * H100_TDP_W / 1e6
print(f"peak facility power: {peak * low:.1f} to {peak * high:.1f} MW; GPUs alone {gpus:.1f} MW")
print(f"model card: {LLAMA_405B_GPU_HOURS * H100_TDP_W / 1e6:,.0f} MWh at 700 W a GPU")
