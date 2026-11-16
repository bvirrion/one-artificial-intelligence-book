"""Prefix beam search, with and without a character bigram of the invented language fitted on
the training sentences: WER and CER against best-path decoding."""
from lab import asr, speech

model, _ = asr.asr("ctc")
lm = asr.char_bigram(u.text for u in speech.corpus(2000, seed=0))
test = speech.corpus(200, seed=1, split="test")
refs = [u.text for u in test]
logps = asr.logits(model, [u.wave for u in test])
decoders = {"best path": asr.ctc_greedy,
            "beam 8": lambda lp: asr.prefix_beam(lp, beam=8),
            "beam 8, bigram 0.5": lambda lp: asr.prefix_beam(lp, beam=8, lm=lm, alpha=0.5),
            "beam 8, bigram 1.0": lambda lp: asr.prefix_beam(lp, beam=8, lm=lm, alpha=1.0)}
print("decoder              WER      CER")
for name, decode in decoders.items():
    hyps = [decode(lp) for lp in logps]
    print(f"{name:<18}  {100 * asr.wer(refs, hyps):5.1f}%  {100 * asr.cer(refs, hyps):5.1f}%")
