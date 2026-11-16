"""The same GAN run with the discriminators' learning rate ten times the generator's."""
import numpy as np
from lab import audio, speech, vocoder
from lab.stepruns import trained


def train(name, steps, scale):
    start = vocoder.vocoder("stft")[0].state_dict()
    return vocoder.train_vocoder({"loss": "gan", "steps": steps, "d_lr_scale": scale}, start)


# The training runs: about 8 minutes, once, then from the cache.
run = trained(__file__, "d_wins", 1000, 10.0)
model = vocoder.Generator()
model.load_state_dict(run["state"])
model.eval()
for step, g_loss, d_loss, sc in run["log"]:
    print(f"step {step:4d}: generator {g_loss:6.3f}, discriminators {d_loss:5.3f}, "
          f"spectral convergence {sc:.3f}")
s = vocoder.scores(lambda x: vocoder.synthesize(model, x))
print(f"after 1,000 steps: spectral convergence {s['sc']:.3f}, log-mel error {s['mel']:.2f},"
      f" above 4 kHz {s['high_db']:+.1f} dB")
wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
info = audio.write_wav(audio.sound_path("10-neural-vocoders", "d_wins.wav"),
                       vocoder.synthesize(model, wave.astype(np.float64)))
print(f"wrote d_wins.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
