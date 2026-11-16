"""Text to sound: the acoustic model's frames, back to log-mel, through the vocoder chapter 11
accepted, loaded from its cached run and never trained here. One sentence in S3's voice, how
long it takes, and what the recogniser hears; then the same frames in the wrong convention."""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab import asr, audio, tts
from s02_frontend import VOCAB
from s04_run import load

CHAPTER = "19-project-a-small-text-to-speech-model"
ASR = asr.asr("ctc")[0]


def accepted_vocoder():
    """Chapter 11's s04_run.load(): its step files share names with ours, so they are loaded
    under their own names and ours are put back afterwards."""
    steps = Path(__file__).resolve().parents[1].parent / "11-project-a-small-vocoder" / "steps"
    names = ("s02_data", "s03_model", "s04_run")
    ours = {k: sys.modules.pop(k) for k in names if k in sys.modules}
    sys.path.insert(0, str(steps))
    try:
        spec = importlib.util.spec_from_file_location("ch11_run", steps / "s04_run.py")
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        return run.load()[0]
    finally:
        sys.path.remove(str(steps))
        for k in ("s02_data", "s03_model"):
            sys.modules.pop(k, None)
        sys.modules.update(ours)


VOC = accepted_vocoder()


def speak(model, text, speaker, convention="log-mel", vocab=VOCAB):
    """The waveform of a sentence. The vocoder reads log-mel (40, T); "normalised" hands it
    the model's normalised frames as they are."""
    frames = model.say(text, speaker, vocab)
    mel = tts.denormalise(frames) if convention == "log-mel" else frames.numpy().T
    with torch.no_grad():
        return VOC(torch.tensor(mel, dtype=torch.float32)[None])[0, 0].numpy()


def read(wave):
    """Chapter 12's recogniser on a waveform."""
    f = asr.features(wave)
    with torch.no_grad():
        lp, n = ASR(f[None], torch.tensor([f.shape[1]]))
    return asr.ctc_greedy(lp[0, : int(n[0])])


def read_mel(mel):
    """The recogniser on log-mel frames (40, T) themselves, with no sound in between."""
    f = (mel - mel.mean(axis=1, keepdims=True)) / (mel.std(axis=1, keepdims=True) + 1e-5)
    with torch.no_grad():
        lp, n = ASR(torch.tensor(f, dtype=torch.float32)[None], torch.tensor([f.shape[1]]))
    return asr.ctc_greedy(lp[0, : int(n[0])])


def hear(model, text, speaker, vocab=VOCAB):
    """What the recogniser reads in the model's own frames: the model judged without the
    vocoder."""
    return read_mel(tts.denormalise(model.say(text, speaker, vocab)))


if __name__ == "__main__":
    model = load()[0]
    text = "nime leso vuri novuhe."
    speak(model, text, "S3")  # the first call pays one-off costs
    start = time.process_time()
    wave = speak(model, text, "S3")
    seconds = time.process_time() - start
    print(f"'{text}' in S3's voice: {len(wave) / 16000:.2f} s of sound in {seconds:.3f} s,"
          f" real-time factor {seconds / (len(wave) / 16000):.3f}")
    print(f"the recogniser hears '{read(wave)}'")
    audio.write_wav(audio.sound_path(CHAPTER, "s3.wav"), wave)
    wrong = speak(model, text, "S3", "normalised")
    print(f"normalised frames: RMS {20 * np.log10(wrong.std() + 1e-9):.1f} dBFS"
          f" against {20 * np.log10(wave.std() + 1e-9):.1f};"
          f" the recogniser hears '{read(wrong)}'")
    audio.write_wav(audio.sound_path(CHAPTER, "wrong.wav"), wrong)
