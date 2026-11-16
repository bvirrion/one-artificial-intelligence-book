"""Two round-trip tests of the deployed pipeline. In frames (frames -> vocoder -> frames)
the hop bug is invisible; in waves (wave -> front end -> vocoder -> wave, against the wave)
it is not. The test: the length within 1% and the error within 5% of training's front end."""
import numpy as np
import torch
from lab import audio, vocoder
from s02_data import accept_set
from s04_run import load
from s06_bug import front_end


def frame_trip(model, frames_fn, wave):
    """Mean |log-mel| difference between the frames given and those of the vocoder's output."""
    frames = frames_fn(wave)
    with torch.no_grad():
        y = model(frames[None])[0, 0].double().numpy()
    again = vocoder.features(y)
    n = min(frames.shape[1], again.shape[1])
    return float((frames[:, :n] - again[:, :n]).abs().mean())


def wave_trip(model, frames_fn, wave):
    """(length out / length in, log-mel error against the input, over the shorter length)."""
    with torch.no_grad():
        y = model(frames_fn(wave)[None])[0, 0].double().numpy()
    n = min(len(y), len(wave))
    err = np.abs(audio.log_mel(wave[:n]) - audio.log_mel(y[:n])).mean()
    return len(y) / len(wave), float(err)


def log10_front_end(wave):
    """A second planted bug: base-10 logarithms where training used natural ones."""
    return vocoder.features(wave) / np.log(10)


if __name__ == "__main__":
    model, _ = load()
    waves = [u.wave.astype(np.float64) for u in accept_set()[0][:6]]
    fronts = {"training's": vocoder.features, "hop 200": front_end, "log10": log10_front_end}
    rows = {name: (np.mean([frame_trip(model, fn, w) for w in waves]),
                   *np.mean([wave_trip(model, fn, w) for w in waves], axis=0))
            for name, fn in fronts.items()}
    reference = rows["training's"][2]  # the wave trip through training's own front end
    print("front end              frame trip   wave trip: length ratio, log-mel error   test")
    for name, (f, ratio, err) in rows.items():
        ok = abs(ratio - 1) < 0.01 and err <= 1.05 * reference
        verdict = "pass" if ok else "FAIL"
        print(f"{name:<20}  {f:10.2f}   {ratio:23.3f}, {err:14.2f}   {verdict}")
