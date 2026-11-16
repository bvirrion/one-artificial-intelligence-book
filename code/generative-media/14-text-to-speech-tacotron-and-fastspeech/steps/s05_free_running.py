"""Synthesis without teacher forcing, 20 sentences each of 2 to 16 words (training had 2 to
5): did the stop flag fire, which tokens were skipped (never a step's peak) or repeated (a
peak again after moving on), and what chapter 12's CTC recogniser reads in the frames."""

import numpy as np
import torch
from lab import asr, speech, tts

LENGTHS = (2, 4, 6, 8, 12, 16)


def seeds(n_words, n=20, seed=50):
    return [seed * 1000 + 10 * n_words + i for i in range(n)]


def sentences(n_words):
    return [speech.sentence(s, (n_words, n_words))[0] for s in seeds(n_words)]


def recognise(ctc, logmel):
    """What the CTC model of chapter 12 reads in (40, T) log-mel frames, normalised as it
    was."""
    f = (logmel - logmel.mean(axis=1, keepdims=True)) / (
        logmel.std(axis=1, keepdims=True) + 1e-5
    )
    with torch.no_grad():
        lp, n = ctc(torch.tensor(f, dtype=torch.float32)[None], torch.tensor([f.shape[1]]))
    return asr.ctc_greedy(lp[0, : int(n[0])])


def faults(weights, toks):
    """(sounds skipped, sounds repeated) from the peaks of a (steps, tokens) weight matrix:
    a token other than a word boundary that is never a peak, or is a peak again after
    moving on."""
    peaks = np.asarray(weights).argmax(axis=1)
    order = [p for i, p in enumerate(peaks) if i == 0 or p != peaks[i - 1]]
    repeated = len(order) - len(set(order))
    sounds = {i for i, t in enumerate(toks) if tts.TOKENS[t] != "|"}
    return len(sounds - set(peaks)), repeated


def free_run(model, ctc, texts):
    """(sentences that never stopped, sentences with a skip or repeat, WER of the
    recogniser)."""
    torch.manual_seed(0)
    unstopped, faulty, hyps = 0, 0, []
    for text in texts:
        toks = tts.tokens(text)
        frames, weights, stopped = model.synthesize(toks, max_steps=400)
        skipped, repeated = faults(weights, toks)
        unstopped, faulty = unstopped + (not stopped), faulty + (skipped + repeated > 0)
        hyps.append(recognise(ctc, tts.denormalise(frames)))
    return unstopped, faulty, asr.wer(texts, hyps)


if __name__ == "__main__":
    model, ctc = tts.tts("attention")[0], asr.asr("ctc")[0]
    print("words   never stopped   skip or repeat   recogniser WER   on real S1 speech")
    for n in LENGTHS:
        unstopped, faulty, wer = free_run(model, ctc, sentences(n))
        real = [speech.utterance(s, tts.SPEAKER, (n, n)) for s in seeds(n)]
        hyps = [recognise(ctc, tts.audio.log_mel(u.wave)) for u in real]
        wer_real = asr.wer([u.text for u in real], hyps)
        print(
            f"{n:5d}   {unstopped:10d}/20   {faulty:11d}/20   {100 * wer:13.1f}%"
            f"   {100 * wer_real:16.1f}%"
        )
