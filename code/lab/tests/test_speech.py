"""lab.speech: the invented language, its spelling, its speakers and its alignments."""
import numpy as np
import pytest
from lab import speech


def pitch(wave, start, end, sr=16000):
    """Autocorrelation pitch of one stretch, 70-400 Hz."""
    seg = wave[int(start * sr):int(end * sr)].astype(np.float64)
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    lo, hi = sr // 400, sr // 70
    return sr / (lo + np.argmax(ac[lo:hi]))


def test_lexicon_and_spelling_rules():
    assert len(speech.LEXICON) == 400 and len(set(speech.LEXICON)) == 400
    assert speech.spell(("k", "a", "k", "i")) == "caki"
    assert speech.spell(("f", "o", "f", "e")) == "phofe"
    assert all(speech.read(speech.spell(w)) == list(w) for w in speech.LEXICON)
    assert set(speech.TEST_WORDS).isdisjoint(speech.TRAIN_WORDS)
    assert set("".join(speech.spell(w) for w in speech.LEXICON)) <= set(speech.ALPHABET)


def test_utterances_are_deterministic_and_aligned():
    u, v = speech.utterance(4), speech.utterance(4)
    np.testing.assert_array_equal(u.wave, v.wave)
    assert u.text == v.text and speech.read(u.text) == u.phonemes
    assert u.wave.dtype == np.float32
    assert 20 * np.log10(np.sqrt(np.mean(u.wave.astype(np.float64) ** 2))) == pytest.approx(-20, abs=0.01)
    assert len(u.alignment) == sum(p != "|" for p in u.phonemes)
    starts, ends = np.array([a[1] for a in u.alignment]), np.array([a[2] for a in u.alignment])
    assert starts[0] == pytest.approx(0.1) and np.all(ends > starts)
    assert np.allclose(starts[1:], ends[:-1], atol=1e-3)
    assert u.seconds == pytest.approx(ends[-1] + 0.1, abs=0.01)
    assert [w for w, _, _ in u.words] == u.text.rstrip(".?").split()


def test_test_split_uses_only_held_out_words():
    texts = " ".join(speech.sentence(i, split="test")[0].rstrip(".?") for i in range(30)).split()
    assert set(texts) <= {speech.spell(w) for w in speech.TEST_WORDS}


def test_given_durations_are_obeyed():
    wave, al = speech.synthesize(["m", "a", "|", "s", "i"], durations=[0.1, 0.3, 0.0, 0.2, 0.25])
    assert [p for p, _, _ in al] == ["m", "a", "s", "i"]
    assert [round(e - s, 3) for _, s, e in al] == [0.1, 0.3, 0.2, 0.25]
    assert len(wave) == int(round(1.05 * 16000))


def test_speakers_differ_in_pitch_and_a_question_rises():
    lows = [pitch(speech.synthesize(["a"], s, durations=[0.4])[0], 0.2, 0.4) for s in speech.SPEAKERS]
    order = np.argsort([s.f0 for s in speech.SPEAKERS])
    assert np.all(np.diff(np.array(lows)[order]) > 0)
    phon = ["l", "a", "m", "o"]
    plain = speech.synthesize(phon, speech.SPEAKERS[0], durations=[0.08, 0.2, 0.08, 0.3])
    asked = speech.synthesize(phon, speech.SPEAKERS[0], durations=[0.08, 0.2, 0.08, 0.3], question=True)
    assert pitch(asked[0], 0.69, 0.75) > 1.15 * pitch(plain[0], 0.69, 0.75)


def test_fricative_s_is_hiss_and_vowel_a_is_voiced():
    wave, al = speech.synthesize(["s", "a"], durations=[0.2, 0.2])
    spec = np.abs(np.fft.rfft(wave[int(0.15 * 16000):int(0.25 * 16000)]))
    f = np.fft.rfftfreq(1600, 1 / 16000)
    assert np.sum(f * spec**2) / np.sum(spec**2) > 3500
    spec = np.abs(np.fft.rfft(wave[int(0.35 * 16000):int(0.45 * 16000)]))
    assert np.sum(f * spec**2) / np.sum(spec**2) < 2000


def test_make_speaker_is_seeded():
    assert speech.make_speaker(3) == speech.make_speaker(3) != speech.make_speaker(4)
