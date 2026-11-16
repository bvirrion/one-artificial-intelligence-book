"""Exercise 5: the SpecAugment model with masks applied at test time, two frequency and two time
masks of a maximum width from 0 to 16, on 100 sentences of training words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lab import asr  # noqa: E402
from s04_greedy_ar import TEST  # noqa: E402

model, _ = asr.seq2seq("s2s_specaug")
refs = [u.text for u in TEST[:100]]
for width in (0, 4, 8, 16):
    rng, hyps = np.random.default_rng(0), []
    for u in TEST[:100]:
        f = asr.features(u.wave)
        if width:
            f = asr.spec_augment(f[None], torch.tensor([f.shape[1]]), rng, freq_width=width,
                                 time_width=width)[0]
        hyps.append(asr.tokens_text(asr.greedy_decode(model, f)[0]))
    print(f"mask width {width:2d}: WER {100 * asr.wer(refs, hyps):5.1f}%")
