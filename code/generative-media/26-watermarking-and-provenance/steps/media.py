"""Chapter 26's marks in sound and images: a spread-spectrum mark, a key's pseudo-random +-1
sequence added at low amplitude, found again by correlating with the same sequence."""
from pathlib import Path

import numpy as np
from lab import audio, codec, scenes, speech, vocoder

KEY, CHIP, STRENGTH = 26, 4, 0.05  # each +-1 held for 4 samples; 0.05 x the speech's RMS
CODEC_DATA = Path(__file__).resolve().parents[2] / "23-audio-inside-language-models/steps"


def clip(n=4, seed=26_000):
    """Four synthetic sentences in three voices, one after the other (16 kHz)."""
    return np.concatenate([speech.utterance(seed + i, speech.SPEAKERS[i % 3], (3, 5)).wave
                           for i in range(n)])


def chips(n, key=KEY):
    return np.random.default_rng(key).choice([-1.0, 1.0], size=n)


def mark_audio(wave, key=KEY, strength=STRENGTH):
    sequence = np.repeat(chips(len(wave) // CHIP + 1, key), CHIP)[: len(wave)]
    return wave + strength * np.sqrt(np.mean(wave**2)) * sequence


def detect_audio(wave, key=KEY):
    """z-score: the chip averages, differenced to take out most of the speech, correlated with
    the key's sequence; about N(0, 1) for a wave the key did not mark."""
    m = len(wave) // CHIP
    y = np.diff(wave[: m * CHIP].reshape(m, CHIP).mean(1), prepend=0.0)
    c = chips(m, key)
    return float(y @ c / np.linalg.norm(y))


def transforms(seed=0):
    """Name -> function of a wave: what a file meets on its way, kept to its length."""
    rng = np.random.default_rng(seed)
    codec_model = codec.codec("init", CODEC_DATA / "speech_data.py")[0]
    gan = vocoder.vocoder("gan")[0]

    def noise(x):
        return x + rng.normal(0.0, np.sqrt(np.mean(x**2)) * 10 ** (-10 / 20), len(x))

    return {"gain x 0.5": lambda x: 0.5 * x,
            "noise at 10 dB SNR": noise,
            "resampled to 8 kHz": lambda x: audio.resample(audio.resample(x, 16000, 8000),
                                                           8000, 16000)[: len(x)],
            "codec round trip": lambda x: codec.rvq_decode(
                codec_model, codec.rvq_encode(codec_model, x))[: len(x)].astype(np.float64),
            "vocoder re-synthesis": lambda x: vocoder.synthesize(gan, x)}


def image(seed=26, size=64):
    rng = np.random.default_rng(seed)
    return scenes.render(scenes.make_scene(rng, size=size, objects=(2, 2)), size=size).numpy()


def pattern(key=KEY, size=64):
    """A +-1 pattern of 64 x 64 pixels, the same in the three channels."""
    return chips(size * size, key).reshape(size, size)


def mark_image(img, key=KEY, strength=0.02):
    return np.clip(img + strength * pattern(key), 0.0, 1.0)


def detect_image(img, key=KEY):
    """The largest z-score over every place the image could have been cut from: a crop moves
    the pattern, so the detector tries each offset (one for a whole image, 289 for a crop of
    48 x 48). The image is high-passed first: each pixel minus the mean of its 4 neighbours."""
    x = np.asarray(img, dtype=np.float64).mean(0)
    x = x - (np.roll(x, 1, 0) + np.roll(x, -1, 0) + np.roll(x, 1, 1) + np.roll(x, -1, 1)) / 4
    full, (h, w) = pattern(key), x.shape
    return max(float((x * full[dy : dy + h, dx : dx + w]).sum() / np.linalg.norm(x))
               for dy in range(65 - h) for dx in range(65 - w))
