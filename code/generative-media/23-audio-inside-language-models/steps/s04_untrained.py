"""Units from an encoder that was never trained: the same k-means on the frames of a CTC model
at its random start. Purity against the phoneme, and against the frame's loudness in tenths
(the decile of its energy among all frames)."""
import numpy as np
import torch
from alm import TEST, corpus, kmeans, states
from common import CTC_HOP, encoder_units, purity, report, unit_table
from lab import asr


def loudness(u, n):
    """Each 40 ms frame's energy in decibels."""
    hop = int(CTC_HOP * u.sr)
    w = np.pad(u.wave, (0, max(0, n * hop - len(u.wave))))
    return [10 * np.log10(np.mean(w[t * hop:(t + 1) * hop] ** 2) + 1e-10) for t in range(n)]


def untrained():
    torch.manual_seed(0)
    return asr.CTCModel().eval()


if __name__ == "__main__":
    for label, encoder in (("trained encoder", asr.asr("ctc")[0]), ("untrained", untrained())):
        centres = kmeans(torch.cat([states(encoder, u.wave) for u in corpus(400, 23)]))
        units = encoder_units(encoder, centres)
        rows = unit_table(TEST[:100], units, CTC_HOP)
        report(label, rows)
        db = np.concatenate([loudness(u, len(units(u))) for u in TEST[:100]])
        tenths = np.searchsorted(np.quantile(db, np.linspace(0.1, 0.9, 9)), db)
        print(f"{'':<26} loudness purity {purity([r[0] for r in rows], tenths.tolist()):5.1f}%"
              " (one tenth is 10%)")
