"""Exercise 5: eight new random voices from lab.speech.make_speaker: the log-mel error of the
vocoder on each, against its pitch and formant scale, as a ratio of the in-voice error of s05."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab import speech, vocoder  # noqa: E402
from s02_data import accept_set  # noqa: E402
from s04_run import load  # noqa: E402

model, _ = load()
base = vocoder.scores(lambda x: vocoder.synthesize(model, x), accept_set()[0])["mel"]
print(f"six training voices: log-mel error {base:.2f}")
print("voice   pitch   formant scale   breath   log-mel error   ratio")
for seed in range(101, 109):
    v = speech.make_speaker(seed)
    s = vocoder.scores(lambda x: vocoder.synthesize(model, x),
                       speech.corpus(6, seed=seed, speakers=(v,), split="test"))
    print(f"{v.name:<6} {v.f0:6.1f}   {v.formant_scale:13.3f}   {v.breath:6.3f}   {s['mel']:13.2f}"
          f"   {s['mel'] / base:5.2f}")
