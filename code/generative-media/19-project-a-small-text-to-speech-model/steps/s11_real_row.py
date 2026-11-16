"""The real row, sized and not run: LJ Speech (one reader, public domain) through this
pipeline would need what lab.speech gives for free. What the hour in the cache holds, what
the pipeline lacks for it, and what training on it would cost at this chapter's speed."""

from pathlib import Path

import numpy as np
from lab import speech, tts
from s04_run import load

LJ = Path(__file__).resolve().parents[4] / ".data-cache/generative-media/ljspeech_1h_16k.npz"

if __name__ == "__main__":
    if not LJ.exists():
        raise SystemExit(f"{LJ.name} is missing: run chapter 11's derive/fetch_ljspeech.py")
    cache = np.load(LJ)
    texts, seconds = cache["text"], cache["lengths"] / 16000
    chars = sorted(set("".join(texts).lower()))
    print(f"LJ Speech in the cache: {len(texts)} clips, {seconds.sum() / 60:.1f} min,"
          f" {np.mean([len(t) for t in texts]):.0f} characters a clip")
    print(f"{len(chars)} distinct characters, against {len(tts.TOKENS)} tokens in our table;"
          f" not one English spelling rule in tts.g2p")
    print("missing: an English front end (letters to phonemes), durations from an aligner,"
          " a recogniser of English to judge it")
    run = load()[1]
    sample = speech.corpus(50, seed=0, speakers=speech.TRAIN_SPEAKERS, n_words=(2, 5))
    frames = 1500 * 16 * np.mean([u.seconds * 100 for u in sample])  # steps x batch x frames
    per_frame = run["seconds"] / frames
    hour = 3600 * 100
    print(f"our run: {run['seconds'] / 60:.1f} min for about {frames / 1e6:.1f} M frames;"
          f" one pass over the hour: {per_frame * hour / 60:.1f} min of one thread")
