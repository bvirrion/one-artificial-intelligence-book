"""The text front end: written text to phonemes by lab.speech's spelling rules inverted, then
to ids through one table, VOCAB, shared by every part of the pipeline; durations from the
generator's exact alignments, which a real corpus would get from a forced aligner."""

from lab import audio, speech, tts

VOCAB = tts.TOKENS  # the one id table: the model and the front end both read it


def ids(text, vocab=VOCAB):
    """Ids of a sentence: the leading silence, the phonemes with word marks, the end mark."""
    index = {t: i for i, t in enumerate(vocab)}
    end = "?" if text.rstrip().endswith("?") else "."
    return [index["<s>"]] + [index[p] for p in tts.g2p(text)] + [index[end]]


if __name__ == "__main__":
    u = speech.utterance(19_000, "S3", (4, 4))
    print(f"'{u.text}' -> {' '.join(tts.g2p(u.text))}")
    print(f"ids {ids(u.text)}")
    frames = len(tts.normalise(audio.log_mel(u.wave)))
    print(f"durations in frames {tts.durations(u, frames)}, {frames} in all")
    print(f"vocabulary of {len(VOCAB)}: {' '.join(VOCAB)}")
