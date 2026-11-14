"""Exercise 4: Llama 3 405B's stated MFU of 38-43 per cent against the 34.5 per cent its card's GPU-hours
imply: the pre-training hours each MFU gives, and the share of the card's hours left for the rest."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

ll = cm.runs()["Llama 3.1 405B"]
peak = cm.ranges()["peak_bf16_dense"][1] * 1e12
for mfu in (0.38, 0.43):
    hours = ll.stated_flop / (mfu * peak * 3600)
    print(f"MFU {mfu:.0%}: pre-training {hours / 1e6:.2f}M GPU-hours, {hours / ll.gpu_hours:.1%} of"
          f" the card's; {1 - hours / ll.gpu_hours:.1%} left")
