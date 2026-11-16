"""Counting errors: edit distance by dynamic programming, word and character error rates on
200 new sentences, and the same rates without normalising the reference."""
from lab import asr, speech

for a, b in (("kitten", "sitting"), ("kasi", "kasu"), ("sa mele lio", "sa mele io pu")):
    print(f"edit distance {a!r} -> {b!r}: {asr.edit_distance(a, b)} characters,"
          f" {asr.edit_distance(a.split(), b.split())} words")

model, _ = asr.asr("ctc")
test = speech.corpus(200, seed=1, split="test")
refs = [u.text for u in test]
hyps = [asr.ctc_greedy(lp) for lp in asr.logits(model, [u.wave for u in test])]
words = sum(len(asr.normalize(r).split()) for r in refs)
print(f"200 utterances, {words:,} words: WER {100 * asr.wer(refs, hyps):.1f}%,"
      f" CER {100 * asr.cer(refs, hyps):.1f}%")
exact = sum(r.split() == h.split() for r, h in zip(refs, hyps, strict=True))
raw = sum(asr.edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps, strict=True))
print(f"without normalising the reference: WER {100 * raw / words:.1f}%;"
      f" sentences right {exact}, against"
      f" {sum(asr.normalize(r) == h for r, h in zip(refs, hyps, strict=True))} normalised")
norm = [(asr.normalize(r), h) for r, h in zip(refs, hyps, strict=True)]
edits = sum(asr.edit_distance(r, h) for r, h in norm)
letters = sum(asr.edit_distance(r.replace(" ", ""), h.replace(" ", "")) for r, h in norm)
print(f"character edits: {edits}; with the spaces removed from both sides: {letters}")
