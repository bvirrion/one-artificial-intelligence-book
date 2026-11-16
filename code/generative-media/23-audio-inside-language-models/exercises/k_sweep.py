"""Exercise 4: semantic units with 16, 64 and 256 centres, the same encoder and frames: purity
by phoneme and by speaker, and units a second after merging repeats."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from alm import TEST, corpus, dedup, kmeans, states  # noqa: E402
from common import CTC_HOP, encoder_units, report, unit_table  # noqa: E402
from lab import asr  # noqa: E402

if __name__ == "__main__":
    encoder = asr.asr("ctc")[0]
    frames = torch.cat([states(encoder, u.wave) for u in corpus(400, 23)])
    utts = TEST[:100]
    seconds = sum(u.seconds for u in utts)
    for k in (16, 64, 256):
        units = encoder_units(encoder, kmeans(frames, k))
        report(f"k = {k}", unit_table(utts, units, CTC_HOP))
        print(f"{'':<26} {sum(len(dedup(units(u))) for u in utts) / seconds:5.1f} units a second")
