"""Exercise 4: beam search for the encoder-decoder, 4 hypotheses kept by total log-probability,
against greedy decoding, on 60 sentences of training words and 60 of new words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from lab import asr  # noqa: E402
from s04_greedy_ar import NEW_WORDS, TEST, transcribe  # noqa: E402


def beam_decode(model, feats, beam=4, max_len=120):
    with torch.no_grad():
        memory, _, pad = model.encode(feats[None], torch.tensor([feats.shape[1]]))
        live, done = [([asr.BOS], 0.0)], []
        for _ in range(max_len):
            grown = []
            for tokens, score in live:
                logp = model.decode(torch.tensor([tokens]), memory, pad)[0, -1].log_softmax(-1)
                logp[asr.TIME0:] = -float("inf")
                top = logp.topk(beam)
                grown += [(tokens + [int(k)], score + float(v)) for v, k in zip(*top, strict=True)]
            grown.sort(key=lambda h: -h[1])
            live = []
            for tokens, score in grown[:beam]:
                (done if tokens[-1] == asr.EOS else live).append((tokens, score))
            if not live:
                break
        best = max(done or live, key=lambda h: h[1])[0]
        return asr.tokens_text(best[1:])


model, _ = asr.seq2seq("s2s")
for name, test in (("training words", TEST[:60]), ("new words", NEW_WORDS[:60])):
    refs, waves = [u.text for u in test], [u.wave for u in test]
    greedy = asr.wer(refs, transcribe(model, waves))
    beamed = asr.wer(refs, [beam_decode(model, asr.features(w)) for w in waves])
    print(f"{name:<15} greedy WER {100 * greedy:5.1f}%   beam of 4 {100 * beamed:5.1f}%")
