"""A planted bug: the text-to-speech front end computes its frames every 12.5 ms (hop 200), the
vocoder was trained on frames every 10 ms (hop 160). Nothing fails; listen."""
import numpy as np
import torch
from lab import audio
from s02_data import accept_set
from s04_run import load

FRONT_END_HOP = 200  # the front end's setting; training used audio.HOP = 160


def front_end(wave):
    """The frames the deployed pipeline hands the vocoder: training's log-mel, but hop 200."""
    return torch.tensor(audio.log_mel(np.asarray(wave, dtype=np.float64), hop=FRONT_END_HOP),
                        dtype=torch.float32)


def deployed(model, wave):
    with torch.no_grad():
        return model(front_end(wave)[None])[0, 0].double().numpy()


if __name__ == "__main__":
    model, _ = load()
    inside, _ = accept_set()
    for u in inside[:3]:
        x = u.wave.astype(np.float64)
        y = deployed(model, x)
        print(f"{u.speaker}: {len(x) / audio.SR:.2f} s in, {len(y) / audio.SR:.2f} s out"
              f" ({len(y) / len(x):.3f}), level {audio.rms_dbfs(y):.1f} dBFS"
              f" (in {audio.rms_dbfs(x):.1f}),"
              f" clipped {int(np.sum(np.abs(y) >= 1))}")
    x = inside[0].wave.astype(np.float64)
    path = audio.sound_path("11-project-a-small-vocoder", "deployed.wav")
    info = audio.write_wav(path, deployed(model, x))
    print(f"wrote deployed.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
