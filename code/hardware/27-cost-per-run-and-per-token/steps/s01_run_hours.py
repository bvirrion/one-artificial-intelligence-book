"""GPU-hours of a training run from 6 N D FLOPs (N parameters, D tokens) at a share of the
dense peak, for Llama 3.1 405B on H100s, against the hours its model card reports."""
from inputs import LLAMA, PEAK

flops = 6 * LLAMA["params"] * LLAMA["tokens"]
print(f"6 N D = {flops:.3g} FLOPs")
for mfu in LLAMA["mfu"]:
    hours = flops / (mfu * PEAK["H100"]) / 3600
    days = hours / LLAMA["gpus"] / 24
    print(f"MFU {mfu:.2f}: {hours / 1e6:5.1f}M GPU-hours, {days:5.1f} days on 16,384 GPUs")
card = LLAMA["gpu_hours"]
print(f"model card: {card / 1e6:5.2f}M GPU-hours, {card / LLAMA['gpus'] / 24:5.1f} days; "
      f"effective MFU {flops / (card * 3600 * PEAK['H100']):.3f}")
