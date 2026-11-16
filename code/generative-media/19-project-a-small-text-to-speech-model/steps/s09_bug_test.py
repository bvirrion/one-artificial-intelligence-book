"""The test that catches it: the vocabulary contract. The front end and the model must use the
same table, checked twice: the tables themselves, and a round trip, text to ids to frames to
the recogniser, on five sentences, which must read at under half of the words wrong."""

from lab import asr, speech
from s02_frontend import VOCAB
from s04_run import load
from s05_join import hear
from s08_bug import NEW


def contract(model, vocab, trained_with=VOCAB):
    """(same table, round-trip WER) for a front-end table."""
    us = [speech.utterance(19_300 + i, "S3", (4, 4)) for i in range(5)]
    heard = [hear(model, u.text, "S3", vocab) for u in us]
    return vocab == trained_with, asr.wer([u.text for u in us], heard)


if __name__ == "__main__":
    model = load()[0]
    for label, vocab in (("same table", VOCAB), ("table changed", NEW)):
        same, wer = contract(model, vocab)
        verdict = "pass" if same and wer < 0.5 else "FAIL"
        print(f"{label:<14} tables equal: {same!s:<5}  round-trip WER {100 * wer:5.1f}%"
              f"  {verdict}")
