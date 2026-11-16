"""Chapter 23's measures of units: each frame's unit against the phoneme under it and the
speaker, as purity, the share of frames whose label is their unit's commonest."""
from collections import Counter

import torch
from alm import frame_labels, states
from lab import asr


def purity(units, labels):
    """In %: frames whose label is the commonest label of their unit."""
    by_unit = {}
    for u, lab in zip(units, labels, strict=True):
        by_unit.setdefault(u, Counter())[lab] += 1
    return 100 * sum(c.most_common(1)[0][1] for c in by_unit.values()) / len(units)


def unit_table(utterances, unit_fn, hop_s):
    """Every frame of the utterances: (unit, phoneme, speaker), units from unit_fn(u)."""
    rows = []
    for u in utterances:
        units = unit_fn(u).tolist()
        for unit, ph in zip(units, frame_labels(u, len(units), hop_s), strict=True):
            rows.append((unit, ph, u.speaker))
    return rows


def report(label, rows):
    units, phones, speakers = zip(*rows, strict=True)
    print(f"{label:<26} {len(set(units)):3d} units  phoneme purity"
          f" {purity(units, phones):5.1f}%  speaker purity {purity(units, speakers):5.1f}%")


def encoder_units(encoder, centres):
    return lambda u: torch.cdist(states(encoder, u.wave), centres).argmin(1)


CTC_HOP = 4 * asr.FRAME_S  # 40 ms
