"""Speech out, the simplest way: each semantic unit read as its commonest phoneme, runs merged,
silences dropped, and the phonemes spoken by lab.speech's synthesiser in voice S1. Chapter 12's
recogniser scores each stage by phoneme error rate."""
from collections import Counter
from itertools import groupby

import numpy as np
from alm import TEST, centres, corpus
from common import CTC_HOP, encoder_units, unit_table
from lab import asr, speech

ENCODER = asr.asr("ctc")[0]


def hear(wave):
    """The recogniser's transcript, read back as phonemes."""
    return [p for p in speech.read(asr.ctc_greedy(asr.logits(ENCODER, [wave])[0])) if p != "|"]


def per(truth, heard):
    return 100 * asr.edit_distance(truth, heard) / len(truth)


if __name__ == "__main__":
    units = encoder_units(ENCODER, centres())
    table = {}
    for unit, ph, _ in unit_table(corpus(400, 23), units, CTC_HOP):
        table.setdefault(unit, Counter())[ph] += 1
    phone = {unit: c.most_common(1)[0][0] for unit, c in table.items()}
    rates = {"the sound": [], "its phonemes, resynthesised": [], "units -> phonemes": [],
             "units -> phonemes -> speech": []}
    for u in TEST[:100]:
        truth = [p for p in u.phonemes if p != "|"]
        said = [p for p, _ in groupby(phone[int(k)] for k in units(u)) if p != "sil"]
        rates["the sound"].append(per(truth, hear(u.wave)))
        rates["its phonemes, resynthesised"].append(
            per(truth, hear(speech.synthesize(truth, speech.SPEAKERS[0])[0])))
        rates["units -> phonemes"].append(per(truth, said))
        rates["units -> phonemes -> speech"].append(
            per(truth, hear(speech.synthesize(said, speech.SPEAKERS[0])[0])))
    for name, r in rates.items():
        print(f"{name:<30} phoneme error rate {np.mean(r):5.1f}%")
    print(f"{len(phone)} units, read as {len(set(phone.values()))} labels")
