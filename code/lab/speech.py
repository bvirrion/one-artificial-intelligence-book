"""Synthetic speech in an invented language (Book 13, Parts II-III): every sound is made here, from a seed.

The language has sixteen phonemes, words of one to three consonant-vowel syllables, and a spelling with
two rules a model has to learn: /k/ is written "c" before a, o and u, and "k" before e and i; /f/ is
written "ph" at the start of a word and "f" elsewhere. Six speakers differ in pitch, vocal-tract length
(a formant scale), spectral tilt, jitter and speaking rate; make_speaker(seed) draws more.

The voice is a source-filter model: a sawtooth at the pitch contour, low-passed by the speaker's tilt,
through three formant resonators whose targets glide from phoneme to phoneme, plus band-limited noise
for fricatives, bursts and aspiration. It is a formant synthesiser, not a recording: nobody's voice.

    synthesize(phonemes, speaker, seed) -> (wave, alignment)   alignment: [(phoneme, start_s, end_s)]
    utterance(seed, speaker=None, n_words=(2, 6), split="train") -> Utterance
    corpus(n, seed, speakers=TRAIN_SPEAKERS, split="train") -> list[Utterance]
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

SR = 16000
BLOCK = 80  # samples per control block (5 ms): formants, pitch and levels change once per block

VOWELS = ("a", "e", "i", "o", "u")
CONSONANTS = ("m", "n", "l", "r", "v", "f", "s", "h", "p", "t", "k")
PHONEMES = VOWELS + CONSONANTS
CODAS = ("n", "s")

# kind, base duration (ms), voicing level, formants (Hz), noise band (Hz) and noise level
_P = {
    "a": ("vowel", 110, 1.0, (800, 1250, 2550), None, 0.0),
    "e": ("vowel", 105, 1.0, (500, 1850, 2600), None, 0.0),
    "i": ("vowel", 100, 0.9, (300, 2250, 3000), None, 0.0),
    "o": ("vowel", 110, 1.0, (500, 900, 2450), None, 0.0),
    "u": ("vowel", 105, 0.9, (330, 800, 2300), None, 0.0),
    "m": ("nasal", 75, 0.35, (260, 1000, 2200), None, 0.0),
    "n": ("nasal", 70, 0.35, (260, 1500, 2500), None, 0.0),
    "l": ("liquid", 65, 0.55, (360, 1300, 2700), None, 0.0),
    "r": ("liquid", 65, 0.55, (420, 1250, 1650), None, 0.0),
    "v": ("fricative", 75, 0.3, (300, 1300, 2400), (1200, 6500), 0.12),
    "f": ("fricative", 105, 0.0, (400, 1300, 2400), (1200, 7000), 0.18),
    "s": ("fricative", 110, 0.0, (400, 1700, 2600), (3800, 7500), 0.45),
    "h": ("fricative", 75, 0.0, (600, 1400, 2500), (500, 4000), 0.15),
    "p": ("plosive", 95, 0.0, (400, 1000, 2300), (300, 1800), 0.6),
    "t": ("plosive", 90, 0.0, (400, 1800, 2700), (3000, 6500), 0.6),
    "k": ("plosive", 95, 0.0, (400, 1900, 2500), (1500, 3500), 0.6),
}
_BANDWIDTHS = (80.0, 110.0, 160.0)


@dataclass(frozen=True)
class Speaker:
    name: str
    f0: float  # mean pitch, Hz
    formant_scale: float  # shorter vocal tract -> higher formants
    tilt: float  # 0..0.9: pole of the one-pole low-pass on the source; higher is darker
    jitter: float  # relative pitch wobble
    rate: float  # durations are divided by it
    breath: float = 0.01  # aspiration noise mixed into voicing


SPEAKERS = (
    Speaker("S1", 115.0, 1.00, 0.70, 0.010, 1.00),
    Speaker("S2", 135.0, 0.95, 0.80, 0.015, 0.90),
    Speaker("S3", 205.0, 1.15, 0.60, 0.010, 1.05),
    Speaker("S4", 230.0, 1.18, 0.55, 0.012, 1.15),
    Speaker("S5", 165.0, 1.07, 0.65, 0.020, 0.95),
    Speaker("S6", 185.0, 1.12, 0.75, 0.008, 1.10, 0.03),
)
TRAIN_SPEAKERS, HELD_OUT_SPEAKER = SPEAKERS[:5], SPEAKERS[5]
BY_NAME = {s.name: s for s in SPEAKERS}


def make_speaker(seed: int, name: str | None = None) -> Speaker:
    """A new random speaker; the six fixed ones lie inside these ranges."""
    rng = np.random.default_rng([13, seed])
    low = rng.random() < 0.5
    f0 = rng.uniform(95, 150) if low else rng.uniform(170, 250)
    scale = rng.uniform(0.92, 1.04) if low else rng.uniform(1.05, 1.22)
    return Speaker(name or f"R{seed}", round(f0, 1), round(scale, 3), round(rng.uniform(0.5, 0.85), 3),
                   round(rng.uniform(0.005, 0.025), 4), round(rng.uniform(0.85, 1.2), 3),
                   round(rng.uniform(0.0, 0.04), 3))


# ---- the lexicon and its spelling ----------------------------------------------------------------

def _make_lexicon(size: int = 400, seed: int = 13) -> tuple[tuple[str, ...], ...]:
    rng = np.random.default_rng(seed)
    onsets = CONSONANTS + ("",)
    words, seen = [], set()
    while len(words) < size:
        n = int(rng.choice([1, 2, 2, 3]))
        word = []
        for _ in range(n):
            onset = onsets[rng.integers(len(onsets))]
            word += ([onset] if onset else []) + [VOWELS[rng.integers(len(VOWELS))]]
        if rng.random() < 0.25:
            word.append(CODAS[rng.integers(len(CODAS))])
        if tuple(word) not in seen and len(word) > 1:
            seen.add(tuple(word))
            words.append(tuple(word))
    return tuple(words)


LEXICON = _make_lexicon()  # 400 words, each a tuple of phonemes
TEST_WORDS = LEXICON[::10]  # every tenth word is never in a training sentence
TRAIN_WORDS = tuple(w for i, w in enumerate(LEXICON) if i % 10)


def spell(word) -> str:
    """Phonemes of one word -> its written form, by the two spelling rules."""
    out = []
    for i, p in enumerate(word):
        nxt = word[i + 1] if i + 1 < len(word) else ""
        if p == "k":
            out.append("c" if nxt in ("a", "o", "u") else "k")
        elif p == "f":
            out.append("ph" if i == 0 else "f")
        else:
            out.append(p)
    return "".join(out)


def read(text: str) -> list[str]:
    """Written text -> phonemes, word boundaries as "|" (the inverse of spell, punctuation dropped)."""
    out = []
    for w in text.lower().replace("?", " ").replace(".", " ").split():
        if out:
            out.append("|")
        i = 0
        while i < len(w):
            if w.startswith("ph", i) and i == 0:
                out.append("f")
                i += 2
            else:
                out.append("k" if w[i] == "c" else w[i])
                i += 1
    return out


ALPHABET = tuple(sorted(set("".join(spell(w) for w in LEXICON)))) + (" ", ".", "?")


# ---- the synthesiser ---------------------------------------------------------------------------

def _resonate(x, freqs, bw, sr):
    """A two-pole resonator of unit gain at 0 Hz whose centre changes once per block."""
    y, zi = np.empty_like(x), np.zeros(2)
    r = np.exp(-np.pi * bw / sr)
    for b, f in enumerate(freqs):
        a1, a2 = -2 * r * np.cos(2 * np.pi * f / sr), r * r
        seg = slice(b * BLOCK, (b + 1) * BLOCK)
        y[seg], zi = signal.lfilter([1 + a1 + a2], [1, a1, a2], x[seg], zi=zi)
    return y


def _smooth(track, width):
    """Moving average over `width` blocks, edges held: the glide between phoneme targets."""
    if width <= 1:
        return track
    pad = np.pad(track, ((width // 2, width - 1 - width // 2),) + ((0, 0),) * (track.ndim - 1), mode="edge")
    kernel = np.ones(width) / width
    if track.ndim == 1:
        return np.convolve(pad, kernel, mode="valid")
    return np.stack([np.convolve(pad[:, j], kernel, mode="valid") for j in range(track.shape[1])], 1)


def default_durations(phonemes, speaker: Speaker, seed: int = 0):
    """Seconds per phoneme ("|" is a word boundary and lasts 0): base length / rate, +-15 % at random,
    the first vowel of a word 20 % longer, the last vowel of the sentence 30 % longer."""
    rng = np.random.default_rng([7, seed])
    out, first, last = [], True, max(i for i, p in enumerate(phonemes) if p in VOWELS)
    for i, p in enumerate(phonemes):
        if p == "|":
            out.append(0.0)
            first = True
            continue
        d = _P[p][1] / 1000 / speaker.rate * rng.uniform(0.85, 1.15)
        if p in VOWELS:
            d *= (1.2 if first else 1.0) * (1.3 if i == last else 1.0)
            first = False
        out.append(d)
    return out


def synthesize(phonemes, speaker: Speaker = SPEAKERS[0], seed: int = 0, sr: int = SR, durations=None,
               question: bool = False, silence: float = 0.1):
    """Phonemes (with "|" between words) -> (float wave at RMS -20 dBFS, alignment).

    The alignment lists (phoneme, start, end) in seconds, without the "|" marks, between `silence`
    seconds of quiet at each end. A question rises in pitch over its last vowel."""
    phonemes = list(phonemes)
    durations = default_durations(phonemes, speaker, seed) if durations is None else list(durations)
    rng = np.random.default_rng([11, seed])
    seq = [(p, d) for p, d in zip(phonemes, durations, strict=True) if p != "|"]
    edges = np.cumsum([silence] + [d for _, d in seq])
    alignment = [(p, round(float(s), 4), round(float(e), 4))
                 for (p, _), s, e in zip(seq, edges[:-1], edges[1:], strict=True)]
    total = edges[-1] + silence
    n_blocks = int(np.ceil(total * sr / BLOCK))
    n = n_blocks * BLOCK
    t_block = (np.arange(n_blocks) + 0.5) * BLOCK / sr

    # control tracks, one value per block, then glided
    index = np.searchsorted(edges, t_block, side="right") - 1  # -1 before, len(seq) after: silence
    inside = (index >= 0) & (index < len(seq))
    formants = np.zeros((n_blocks, 3))
    voicing, noise = np.zeros(n_blocks), np.zeros(n_blocks)
    for b in range(n_blocks):
        k = min(max(index[b], 0), len(seq) - 1)
        kind, _, voice, fmt, _, level = _P[seq[k][0]]
        formants[b] = np.minimum(np.array(fmt) * speaker.formant_scale, 0.45 * sr)
        if inside[b]:
            voicing[b] = voice
            noise[b] = level if kind == "fricative" else 0.0
    formants = _smooth(formants, 7)
    voicing, noise = _smooth(voicing, 3), _smooth(noise, 3)

    # pitch: declination from +8 % to -8 %, a 5 % lift on each word's first vowel, a question rise
    progress = np.clip((t_block - silence) / max(total - 2 * silence, 1e-3), 0, 1)
    f0 = speaker.f0 * (1.08 - 0.16 * progress)
    k_word_start, word_first = [], True
    for p in phonemes:
        if p == "|":
            word_first = True
        elif p in VOWELS:
            k_word_start.append(word_first)
            word_first = False
    vowel_spans = [(s, e) for p, s, e in alignment if p in VOWELS]
    for (s, e), lift in zip(vowel_spans, k_word_start, strict=True):
        if lift:
            f0[(t_block >= s) & (t_block < e)] *= 1.05
    if question and vowel_spans:
        s, e = vowel_spans[-1]
        rise = np.clip((t_block - s) / max(e - s, 1e-3), 0, 1)
        f0 *= 1.0 + 0.35 * rise
    f0 = _smooth(f0, 5) * (1 + speaker.jitter * _smooth(rng.standard_normal(n_blocks), 3))

    # the voiced source: a sawtooth at the pitch, darkened by the tilt, then the formants
    f0_samples = np.interp(np.arange(n) / sr, t_block, f0)
    phase = np.cumsum(f0_samples / sr) + rng.random()
    source = 2 * (phase % 1.0) - 1
    source = signal.lfilter([1 - speaker.tilt], [1, -speaker.tilt], source)
    source = source * np.repeat(voicing, BLOCK) + speaker.breath * rng.standard_normal(n) * np.repeat(voicing, BLOCK)
    voiced = source
    for j in range(3):
        voiced = _resonate(voiced, formants[:, j], _BANDWIDTHS[j], sr)

    # noise: fricatives in their bands, plosive bursts after a closure
    hiss = np.zeros(n)
    env = np.repeat(noise, BLOCK)
    for p in sorted({p for p, _ in seq if _P[p][0] == "fricative"}):
        lo, hi = _P[p][4]
        sos = signal.butter(4, [lo, min(hi, 0.47 * sr)], btype="band", fs=sr, output="sos")
        mask = np.zeros(n)
        for q, s, e in alignment:
            if q == p:
                mask[int(s * sr):int(e * sr)] = 1.0
        mask = np.convolve(mask, np.ones(80) / 80, mode="same")
        hiss += signal.sosfilt(sos, rng.standard_normal(n)) * env * mask * 3
    for p, s, e in alignment:
        if _P[p][0] != "plosive":
            continue
        lo, hi = _P[p][4]
        sos = signal.butter(2, [lo, min(hi, 0.47 * sr)], btype="band", fs=sr, output="sos")
        release = s + 0.6 * (e - s)
        a, b = int(release * sr), int(e * sr)
        burst = signal.sosfilt(sos, rng.standard_normal(b - a))
        decay = np.exp(-np.arange(b - a) / (0.006 * sr))
        hiss[a:b] += burst * (0.6 * decay + 0.08) * 3

    wave = voiced + hiss
    wave = wave[:int(round(total * sr))]
    rms = np.sqrt(np.mean(wave**2))
    wave = wave * (0.1 / rms)  # -20 dBFS
    return wave.astype(np.float32), alignment


# ---- utterances and corpora --------------------------------------------------------------------

@dataclass
class Utterance:
    text: str
    phonemes: list
    wave: np.ndarray
    sr: int
    alignment: list
    speaker: str
    words: list = field(default_factory=list)  # (written word, start_s, end_s)

    @property
    def seconds(self) -> float:
        return len(self.wave) / self.sr


def sentence(seed: int, n_words=(2, 6), split: str = "train"):
    """(text, phonemes, question): words drawn from the split's vocabulary; one in four is a question."""
    rng = np.random.default_rng([3, seed])
    vocab = TRAIN_WORDS if split == "train" else TEST_WORDS if split == "test" else LEXICON
    words = [vocab[i] for i in rng.integers(0, len(vocab), int(rng.integers(n_words[0], n_words[1] + 1)))]
    question = bool(rng.random() < 0.25)
    phonemes = []
    for w in words:
        phonemes += (["|"] if phonemes else []) + list(w)
    text = " ".join(spell(w) for w in words) + ("?" if question else ".")
    return text, phonemes, question


def utterance(seed: int, speaker: Speaker | str | None = None, n_words=(2, 6), split: str = "train",
              sr: int = SR) -> Utterance:
    """One sentence, spoken. With speaker=None the speaker is drawn from the five training speakers."""
    if speaker is None:
        speaker = TRAIN_SPEAKERS[np.random.default_rng([5, seed]).integers(len(TRAIN_SPEAKERS))]
    speaker = BY_NAME[speaker] if isinstance(speaker, str) else speaker
    text, phonemes, question = sentence(seed, n_words, split)
    wave, alignment = synthesize(phonemes, speaker, seed, sr, question=question)
    words, k = [], 0
    for w in text.rstrip(".?").split():
        size = len(read(w))
        words.append((w, alignment[k][1], alignment[k + size - 1][2]))
        k += size
    return Utterance(text, phonemes, wave, sr, alignment, speaker.name, words)


def corpus(n: int, seed: int, speakers=TRAIN_SPEAKERS, split: str = "train", n_words=(2, 6)):
    """n utterances; utterance i has seed (seed, i) folded to one integer, and speaker i % len(speakers)."""
    return [utterance(seed * 100003 + i, speakers[i % len(speakers)], n_words, split) for i in range(n)]
