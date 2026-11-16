"""Autoregressive decoding, one letter at a time, against chapter 12's CTC model: on 200 new
sentences of training words, and on 200 sentences of words neither model has heard."""
import time

from lab import asr, speech


def transcribe(model, waves, **kw):
    return [asr.tokens_text(asr.greedy_decode(model, asr.features(w), **kw)[0]) for w in waves]


TEST = speech.corpus(200, seed=1)  # new sentences, words of the training split
NEW_WORDS = speech.corpus(200, seed=1, split="test")  # words never trained on

if __name__ == "__main__":
    ctc, _ = asr.asr("ctc")
    s2s, _ = asr.seq2seq("s2s")
    seen = {asr.normalize(u.text) for u in speech.corpus(2000, seed=0)}
    repeats = sum(asr.normalize(u.text) in seen for u in TEST)
    print(f"test sentences also in training: {repeats}")
    print("model             training words: WER, CER   new words: WER, CER")
    hyps, seconds = {}, 0.0
    for name in ("CTC (chapter 12)", "encoder-decoder"):
        cells = []
        for test in (TEST, NEW_WORDS):
            refs, waves = [u.text for u in test], [u.wave for u in test]
            start = time.perf_counter()
            if name == "encoder-decoder":
                h = transcribe(s2s, waves)
                seconds += time.perf_counter() - start
            else:
                h = [asr.ctc_greedy(lp) for lp in asr.logits(ctc, waves)]
            cells += [100 * asr.wer(refs, h), 100 * asr.cer(refs, h)]
            hyps[name] = h
        a, b, c, d = cells
        print(f"{name:<17} {a:16.1f}%, {b:4.1f}%  {c:10.1f}%, {d:4.1f}%")
    speech_s = sum(u.seconds for u in TEST + NEW_WORDS)
    print(f"encoder-decoder: {seconds / speech_s:.3f} s of one thread a second of speech")
    print("new words:")
    for u, a, b in list(zip(NEW_WORDS, *hyps.values(), strict=True))[1:4]:
        print(f"  {asr.normalize(u.text):<24} CTC {a:<24} enc-dec {b}")
