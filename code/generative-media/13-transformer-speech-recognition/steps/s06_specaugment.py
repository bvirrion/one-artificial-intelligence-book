"""SpecAugment: the same model trained with two frequency masks and two time masks on every
utterance. WER on the training voices and on the held-out S6, and the masks left on at test."""
import numpy as np
import torch
from lab import asr, speech
from s04_greedy_ar import TEST, transcribe

S6 = speech.corpus(60, seed=2, speakers=(speech.HELD_OUT_SPEAKER,))  # training words


def masked(model, utterances, seed=0):
    """Transcripts with the training masks applied to the test frames as well."""
    rng, out = np.random.default_rng(seed), []
    for u in utterances:
        f = asr.features(u.wave)
        x = asr.spec_augment(f[None], torch.tensor([f.shape[1]]), rng)[0]
        out.append(asr.tokens_text(asr.greedy_decode(model, x)[0]))
    return out


if __name__ == "__main__":
    sets = {"training voices": TEST[:100], "S6, held out": S6}
    print("model                         training voices   S6, held out")
    for name in ("s2s", "s2s_specaug"):
        model, _ = asr.seq2seq(name)
        cells = [asr.wer([u.text for u in s], transcribe(model, [u.wave for u in s]))
                 for s in sets.values()]
        print(f"{name:<28}  {100 * cells[0]:13.1f}%  {100 * cells[1]:12.1f}%")
    cells = [asr.wer([u.text for u in s], masked(model, s)) for s in sets.values()]
    label = "s2s_specaug, masks at test"
    print(f"{label:<28}  {100 * cells[0]:13.1f}%  {100 * cells[1]:12.1f}%")
