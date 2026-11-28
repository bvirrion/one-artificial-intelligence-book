"""Energy per training token of Llama 3.1 405B, three ways: from the H100's peak rate, from the
rate the paper reports reaching, and from the GPU-hours the model card lists. lab.perfmodel
gives the run's time at a rate; every GPU is priced at its 700 W."""
from lab.perfmodel import training_seconds
from published import (
    H100_BF16_SPARSE,
    H100_TDP_W,
    LLAMA_405B_GPU_HOURS,
    LLAMA_GPUS,
    LLAMA_PARAMS,
    LLAMA_TFLOPS,
    LLAMA_TOKENS,
)

peak = H100_BF16_SPARSE / 2  # dense: the data sheet's figure is with 2:4 sparsity, twice it
print(f"FLOPs per token, 6 N: {6 * LLAMA_PARAMS:.3g}")
reached = LLAMA_TFLOPS * 1e12
for name, rate, k in (("at peak, 6 N", peak, 6), ("at 400 TFLOP/s, 6 N", reached, 6),
                      ("at 400 TFLOP/s, 8 N", reached, 8)):
    # perfmodel's estimate is 8 T P / (n X), with recomputation; k / 8 rescales it
    seconds = training_seconds(LLAMA_TOKENS, LLAMA_PARAMS, LLAMA_GPUS, rate) * k / 8
    hours = seconds * LLAMA_GPUS / 3600
    joules = hours * 3600 * H100_TDP_W / LLAMA_TOKENS
    print(f"{name:21} {seconds / 86400:5.1f} days, {hours / 1e6:5.1f}M GPU-hours, "
          f"{joules:4.2f} J a token")
joules = LLAMA_405B_GPU_HOURS * 3600 * H100_TDP_W / LLAMA_TOKENS
print(f"model card's hours    {LLAMA_405B_GPU_HOURS / 1e6:5.2f}M GPU-hours, "
      f"{joules:4.2f} J a token")
