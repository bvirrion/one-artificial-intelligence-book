"""Acoustic tokens: the codec of chapter 18, trained again on speech (cached run), 40 frames a
second; its first codebook's code for each frame, measured like the semantic units."""
from alm import DATA, TEST
from common import report, unit_table
from lab import codec, speech

if __name__ == "__main__":
    model, run = codec.codec("init", DATA)
    print(f"speech codec trained in {run['seconds'] / 60:.1f} min; codes in use per codebook"
          f" {run['log'][-1][2]}")
    for q in range(2):
        rows = unit_table(TEST[:100], lambda u, q=q: codec.rvq_encode(model, u.wave)[:, q],
                          codec.HOP / speech.SR)
        report(f"codec tokens, codebook {q + 1}", rows)
