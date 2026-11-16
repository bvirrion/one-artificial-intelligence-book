"""The data: 30 minutes of all six lab.speech voices for training, new sentences of the same
voices for acceptance, and a seventh voice that nothing trains on."""
from pathlib import Path

import numpy as np
import torch
from lab import audio, speech, vocoder

LJ = Path(__file__).resolve().parents[4] / ".data-cache/generative-media/ljspeech_1h_16k.npz"

S7 = speech.make_speaker(7, "S7")


def training_data(n=900, seed=31):
    """(waves, log-mel frames) of n utterances, voices S1 to S6 in turn."""
    utterances = speech.corpus(n, seed=seed, speakers=speech.SPEAKERS)
    waves = [torch.tensor(u.wave, dtype=torch.float32) for u in utterances]
    return waves, [vocoder.features(w.numpy()) for w in waves]


def accept_set():
    """24 utterances of the six voices, words of the test split; 12 of S7."""
    inside = speech.corpus(24, seed=41, speakers=speech.SPEAKERS, split="test")
    return inside, speech.corpus(12, seed=43, speakers=(S7,), split="test")


def ljspeech(train_minutes=20, test_minutes=5):
    """Recorded speech: the clips of derive/fetch_ljspeech.py in archive order, the first
    train_minutes for training, the last test_minutes for acceptance (waves as float32)."""
    if not LJ.exists():
        raise FileNotFoundError(f"{LJ.name} is missing: run derive/fetch_ljspeech.py")
    cache = np.load(LJ)
    edges = np.concatenate([[0], np.cumsum(cache["lengths"])])
    clips = [cache["audio"][a:b].astype(np.float32)
             for a, b in zip(edges[:-1], edges[1:], strict=True)]
    seconds = np.cumsum([len(c) for c in clips]) / audio.SR
    pairs = list(zip(clips, seconds, strict=True))
    train = [torch.tensor(c) for c, s in pairs if s <= 60 * train_minutes]
    test = [c for c, s in pairs if s > seconds[-1] - 60 * test_minutes]
    return (train, [vocoder.features(w.numpy()) for w in train]), test


if __name__ == "__main__":
    waves, mels = training_data()
    minutes = sum(len(w) for w in waves) / audio.SR / 60
    frames = sum(m.shape[1] for m in mels)
    print(f"training: {len(waves)} utterances, {minutes:.1f} min, {frames:,}"
          f" frames of {vocoder.N_MELS} bands")
    for s in speech.SPEAKERS:
        print(f"  {s.name}: pitch {s.f0:5.1f} Hz, formant scale {s.formant_scale:.3f}")
    inside, s7 = accept_set()
    for name, us in (("acceptance, six voices", inside), ("acceptance, S7", s7)):
        seconds = sum(len(u.wave) for u in us) / audio.SR
        print(f"{name}: {len(us)} utterances, {seconds:.1f} s")
    print(f"S7: pitch {S7.f0} Hz, formant scale {S7.formant_scale}, breath {S7.breath}")
    words = {w for u in inside + s7 for w, _, _ in u.words}
    shared = words & set(map(speech.spell, speech.TRAIN_WORDS))
    print(f"words in the acceptance sets also in training: {len(shared)}"
          f" of {len(words)}")
    level = np.mean([audio.rms_dbfs(u.wave) for u in inside])
    print(f"level of every utterance: {level:.1f} dBFS")
