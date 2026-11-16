"""Exercise 4: a third convention bug. The front end floors the mel energies at 1e-10 where
training floored them at 1e-5 (lab.audio.FLOOR). The two round-trip tests of s07, on speech and
on speech with a second of silence in the middle."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lab import audio, vocoder  # noqa: E402
from s02_data import accept_set  # noqa: E402
from s04_run import load  # noqa: E402
from s05_accept import silence_level  # noqa: E402
from s07_bug_test import frame_trip, wave_trip  # noqa: E402


def low_floor(wave):
    return torch.tensor(audio.log_mel(np.asarray(wave, dtype=np.float64), floor=1e-10), dtype=torch.float32)


model, _ = load()
speech = [u.wave.astype(np.float64) for u in accept_set()[0][:6]]
gap = [np.concatenate([w[:len(w) // 2], np.zeros(audio.SR), w[len(w) // 2:]]) for w in speech]
for label, waves in (("speech", speech), ("speech + 1 s of silence", gap)):
    for name, fn in (("training's floor", vocoder.features), ("floor 1e-10", low_floor)):
        f = np.mean([frame_trip(model, fn, w) for w in waves])
        ratio, err = np.mean([wave_trip(model, fn, w) for w in waves], axis=0)
        print(f"{label:<24} {name:<17} frame trip {f:5.2f}; wave trip {ratio:.3f}, {err:.2f}")
with torch.no_grad():
    digital = model(low_floor(np.zeros(audio.SR))[None])[0, 0].double().numpy()
print(f"output for digital silence: training's floor {silence_level(model):.1f} dBFS,"
      f" floor 1e-10 {audio.rms_dbfs(digital):.1f} dBFS")
