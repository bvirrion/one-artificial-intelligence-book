"""From written text to sounds: lab.speech's two spelling rules, inverted, give the phonemes;
the token set the acoustic models read; and one sentence's tokens with their durations in
frames."""

from lab import audio, speech, tts

words = speech.LEXICON
right = sum(tts.g2p(speech.spell(w)) == list(w) for w in words)
print(f"rule-based g2p: {right} of {len(words)} words right")
for w in ("kasi", "caru", "phisi", "sefo"):
    print(f"  {w!r} -> {tts.g2p(w)}")
print(f"{len(tts.TOKENS)} tokens: {' '.join(tts.TOKENS)}")
u = tts.corpus(1, seed=3)[0]
frames = audio.log_mel(u.wave).shape[1]
pairs = zip(tts.tokens(u.text), tts.durations(u, frames), strict=True)
print(f"{u.text!r}, {frames} frames:")
print("  " + " ".join(f"{tts.TOKENS[t]}:{d}" for t, d in pairs))
