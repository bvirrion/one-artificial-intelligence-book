"""Chart data: phoneme and speaker purity of semantic units (trained and untrained encoder) and
of the speech codec's first two codebooks, on 100 test sentences (s02-s04)."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from alm import DATA, TEST, centres, corpus, kmeans, states  # noqa: E402
from common import CTC_HOP, encoder_units, purity, unit_table  # noqa: E402
from lab import asr, codec, speech  # noqa: E402
from s04_untrained import untrained  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
fresh = untrained()
fresh_centres = kmeans(torch.cat([states(fresh, u.wave) for u in corpus(400, 23)]))
model = codec.codec("init", DATA)[0]
sources = [("units", encoder_units(asr.asr("ctc")[0], centres()), CTC_HOP),
           ("untrained", encoder_units(fresh, fresh_centres), CTC_HOP),
           ("codebook 1", lambda u: codec.rvq_encode(model, u.wave)[:, 0], codec.HOP / speech.SR),
           ("codebook 2", lambda u: codec.rvq_encode(model, u.wave)[:, 1], codec.HOP / speech.SR)]
with open(OUT / "purity.csv", "w", encoding="utf8") as f:
    f.write("tokens,phoneme,speaker\n")
    for name, fn, hop in sources:
        units, phones, speakers = zip(*unit_table(TEST[:100], fn, hop), strict=True)
        f.write(f"{name},{purity(units, phones):.1f},{purity(units, speakers):.1f}\n")
