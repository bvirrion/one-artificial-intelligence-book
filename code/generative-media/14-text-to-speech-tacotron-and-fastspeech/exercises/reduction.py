"""Exercise 4: decoder steps the attention model takes for the sentences of s05, against the
steps of a decoder writing one frame a step."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lab import tts  # noqa: E402
from s05_free_running import LENGTHS, sentences  # noqa: E402

if __name__ == "__main__":
    model = tts.tts("attention")[0]
    torch.manual_seed(0)
    print(f"words   decoder steps   frames (one-frame steps)   R = {tts.R}")
    for n in LENGTHS:
        steps = [
            model.synthesize(tts.tokens(t), max_steps=400)[1].shape[0] for t in sentences(n)
        ]
        print(f"{n:5d}   {np.mean(steps):13.1f}   {tts.R * np.mean(steps):24.1f}")
