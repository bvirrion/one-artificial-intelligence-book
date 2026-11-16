"""Chapter 17's pipeline, built from earlier chapters' cached models: chapter 12's CTC
recogniser, Book 9's assistant, chapter 14's duration model, chapter 10's GAN vocoder.
Nothing is trained here; every time is process time of one thread."""

import time
from functools import lru_cache

import numpy as np
import torch
from lab import asr, assistant, audio, speech, tts, vocoder

FRAME = 0.01  # seconds a log-mel frame (hop 160 at 16 kHz)
TAIL = 1500  # ms of silence after each user turn: the user waits for the answer


@lru_cache(maxsize=1)
def models():
    """(recogniser, (assistant, tokenizer), duration TTS, vocoder): cached, in eval mode."""
    voc = vocoder.vocoder("gan")[0]
    return asr.asr("ctc")[0], assistant.assistant(), tts.tts("duration")[0], voc


def warm_up():
    """One pass of every model on a short input: the first call of each pays one-off costs."""
    recognise(turn(0)[0])
    vocode(synthesize(spoken_reply(reply("hello"), 0)))


def clock(fn, *args):
    """(result, seconds of process time)."""
    start = time.process_time()
    out = fn(*args)
    return out, time.process_time() - start


def recognise(wave, chunk=None, left=100, right=0):
    """CTC greedy reading of a wave. With chunk (frames), the recogniser sees the frames chunk
    by chunk, each with `left` frames of past and `right` of future context (lookahead), and
    keeps only the chunk's own outputs."""
    ctc = models()[0]
    f = asr.features(wave)
    with torch.no_grad():
        if chunk is None:
            lp, n = ctc(f[None], torch.tensor([f.shape[1]]))
            return asr.ctc_greedy(lp[0, : int(n[0])])
        parts = []
        for s in range(0, f.shape[1], chunk):
            a = max(0, s - left)
            x = f[:, a : s + chunk + right]
            lp, _ = ctc(x[None], torch.tensor([x.shape[1]]))
            first = (s - a) // ctc.stride
            parts.append(lp[0, first : first + -(-min(chunk, f.shape[1] - s) // ctc.stride)])
        return asr.ctc_greedy(torch.cat(parts))


def reply(text, max_new=24):
    """The assistant's written answer to the recognised question."""
    model, tok = models()[1]
    return assistant.chat(model, tok, [{"role": "user", "content": text}], max_new=max_new)


def spoken_reply(answer, seed):
    """Our synthesiser speaks only lab.speech's invented language, so it says a sentence of
    that language with as many words as the answer, two to six: the timing is what this
    chapter measures, not the meaning."""
    n = int(np.clip(len(answer.split()), 2, 6))
    return speech.sentence(seed, (n, n))[0]


def synthesize(text):
    """Chapter 14's duration model: log-mel frames (40, T) of a sentence."""
    with torch.no_grad():
        frames = models()[2].synthesize(torch.tensor(tts.tokens(text)))[0]
    return torch.tensor(tts.denormalise(frames), dtype=torch.float32)


def vocode(mel):
    with torch.no_grad():
        return models()[3](mel[None])[0, 0].numpy()


def vocode_chunks(mel, chunk=32, overlap=0):
    """The vocoder on chunks of `chunk` frames; with overlap, each chunk also sees `overlap`
    frames on each side and the joins are cross-faded over `overlap` frames of samples."""
    hop, out = audio.HOP, []
    for s in range(0, mel.shape[1], chunk):
        a, b = max(0, s - overlap), min(mel.shape[1], s + chunk + overlap)
        wave = vocode(mel[:, a:b])
        out.append((s, wave[(s - a) * hop :], a))
    total = np.zeros(mel.shape[1] * hop)
    weight = np.zeros_like(total)
    for s, wave, _ in out:
        n = min(len(wave), len(total) - s * hop)
        w = np.ones(n)
        if overlap:
            ramp = np.linspace(0, 1, overlap * hop)
            if s > 0:
                w[: len(ramp)] = ramp[: n]
            if s + chunk < mel.shape[1] and n > chunk * hop:
                tail = n - chunk * hop
                w[chunk * hop :] = ramp[::-1][:tail]
        else:
            n = min(n, chunk * hop)
            w = w[:n]
        total[s * hop : s * hop + n] += w * wave[:n]
        weight[s * hop : s * hop + n] += w
    return total / np.maximum(weight, 1e-8)


def active(wave, threshold_db=-45.0):
    """Energy voice activity, one decision per 10-ms frame: RMS above threshold_db dBFS."""
    n = len(wave) // audio.HOP
    frames = wave[: n * audio.HOP].reshape(n, audio.HOP)
    rms = np.sqrt((frames**2).mean(1)) + 1e-12
    return 20 * np.log10(rms) > threshold_db


def endpoint(wave, silence_ms):
    """The frame at which a silence-based detector declares the turn over: the first time
    `silence_ms` of silence follows speech. None if it never does."""
    act, need, quiet, seen = active(wave), silence_ms // 10, 0, False
    for i, a in enumerate(act):
        seen = seen or a
        quiet = 0 if a else quiet + 1
        if seen and quiet >= need:
            return i
    return None


def speech_only(wave, end):
    """The turn up to 0.1 s after its last word: what the recogniser was trained on."""
    return wave[: int((end + 0.1) * 16000)]


def turn(seed, speaker="S1", pause_ms=0, n_words=(4, 4)):
    """A user's turn: one sentence, optionally cut in two by a pause after its second word
    (a user who stops to think), then 1.5 s of silence. Returns (wave, text, end of speech in
    seconds)."""
    u = speech.utterance(seed, speaker, n_words)
    wave = u.wave
    if pause_ms:
        cut = int(u.words[1][2] * u.sr)
        wave = np.concatenate([wave[:cut], np.zeros(pause_ms * 16), wave[cut:]])
    end = u.words[-1][2] + pause_ms / 1000
    return np.concatenate([wave, np.zeros(TAIL * 16)]), u.text, end


def system_says(seed, n_words=6):
    """The system's spoken reply: a sentence of n_words through the synthesiser and vocoder."""
    return vocode(synthesize(speech.sentence(seed, (n_words, n_words))[0]))


def first_speech(mic, need=3, threshold_db=-45.0):
    """Seconds at which `need` active frames in a row have been heard (None if never): the
    moment a barge-in detector fires."""
    run = 0
    for i, a in enumerate(active(mic, threshold_db)):
        run = run + 1 if a else 0
        if run >= need:
            return (i + 1) * FRAME
    return None


def room(wave, seed=0, gain=0.3, delay_ms=20, decay_ms=10, length_ms=50):
    """What the microphone hears of the loudspeaker: the wave through a simulated room, a
    delay then an exponentially decaying random impulse response."""
    rng = np.random.default_rng(seed)
    n, d = length_ms * 16, delay_ms * 16
    h = np.zeros(n)
    t = np.arange(n - d)
    h[d:] = rng.standard_normal(n - d) * np.exp(-t / (decay_ms * 16))
    h *= gain / np.sqrt((h**2).sum())
    return np.convolve(wave, h)[: len(wave)]
