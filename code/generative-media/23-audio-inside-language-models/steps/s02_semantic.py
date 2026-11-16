"""Semantic units (cached k-means): chapter 12's CTC encoder, its output layer dropped, gives a
vector every 40 ms; k-means with 64 centres on 400 training sentences; each frame's unit is its
nearest centre. Purity against the phoneme under the frame, and against the speaker."""
from alm import TEST, centres
from common import CTC_HOP, encoder_units, report, unit_table
from lab import asr

if __name__ == "__main__":
    encoder = asr.asr("ctc")[0]
    rows = unit_table(TEST[:100], encoder_units(encoder, centres()), CTC_HOP)
    report("semantic units", rows)
    phones = [p for _, p, _ in rows]
    top = max(set(phones), key=phones.count)
    print(f"{len(rows):,d} frames; the commonest label, '{top}', is"
          f" {100 * phones.count(top) / len(rows):.1f}% of them; 5 speakers, one is 20%")
