"""The real row: the same run on 20 minutes of LJ Speech (one reader, public domain), and both
vocoders on 5 held-out minutes of it and on the six synthetic voices."""
from types import SimpleNamespace

import numpy as np
from lab import audio, vocoder
from s02_data import accept_set, ljspeech
from s04_run import load
from s05_accept import silence_level

(train, _), test = ljspeech()
minutes = [sum(len(w) for w in clips) / audio.SR / 60 for clips in (train, test)]
print(f"LJ Speech: {len(train)} clips, {minutes[0]:.1f} min to train;"
      f" {len(test)} clips, {minutes[1]:.1f} min held out")
sets = {"six voices": accept_set()[0], "LJ Speech": [SimpleNamespace(wave=w) for w in test]}
models = {"trained on lab.speech": load("speech"), "trained on LJ Speech": load("ljspeech")}
print("vocoder                 test set      spectral conv.   log-mel error   above 4 kHz")
for name, (model, run) in models.items():
    for label, utterances in sets.items():
        s = vocoder.scores(lambda x, m=model: vocoder.synthesize(m, x), utterances)
        print(f"{name:<22}  {label:<11}  {s['sc']:14.3f}  {s['mel']:14.2f}"
              f"  {s['high_db']:+9.1f} dB")
    print(f"  {run['seconds'] / 60:.1f} min of training;"
          f" from silence {silence_level(model):.1f} dBFS")
y = vocoder.synthesize(models["trained on LJ Speech"][0], test[0].astype(np.float64))
info = audio.write_wav(audio.sound_path("11-project-a-small-vocoder", "ljspeech.wav"), y)
print(f"wrote ljspeech.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
