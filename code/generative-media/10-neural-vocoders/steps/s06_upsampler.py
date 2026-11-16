"""All samples at once: lab.vocoder's Generator, trained with an L1 loss on the waveform."""
import numpy as np
import torch
from lab import audio, speech, vocoder
from lab.stepruns import trained


def train(name, steps):
    return vocoder.train_vocoder({"loss": name, "steps": steps})


# The training runs: about 6 minutes, once, then from the cache.
def load(name="l1", steps=3000):
    run = trained(__file__, name, steps)
    model = vocoder.Generator()
    model.load_state_dict(run["state"])
    return model.eval(), run


if __name__ == "__main__":
    model, run = load()
    mel = torch.zeros(1, vocoder.N_MELS, 100)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters; "
          f"{mel.shape[2]} frames in, {model(mel).shape[2]} samples out")
    for step, loss, _, sc in run["log"][4::5]:
        print(f"step {step:4d}: L1 {loss:.4f}, spectral convergence {sc:.3f}")
    s = vocoder.scores(lambda x: vocoder.synthesize(model, x))
    print(f"spectral convergence {s['sc']:.3f}; log-mel error {s['mel']:.2f} nats; "
          f"above 4 kHz {s['high_db']:+.1f} dB against the original")
    wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
    y = vocoder.synthesize(model, wave.astype(np.float64))
    info = audio.write_wav(audio.sound_path("10-neural-vocoders", "l1.wav"), y)
    print(f"wrote l1.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
