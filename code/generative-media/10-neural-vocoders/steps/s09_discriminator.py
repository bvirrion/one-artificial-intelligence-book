"""Add a multi-period discriminator and feature matching to the STFT loss for 2,000 more
steps, at lab.vocoder's weights and at a tenth of them; against 2,000 more steps of the STFT
loss alone."""
import numpy as np
from lab import audio, speech, vocoder
from lab.stepruns import trained


def train(name, steps, weights=None):
    """2,000 more steps from the STFT-loss generator: the STFT loss alone, or, with weights,
    the GAN losses too, adversarial and feature matching scaled by weights."""
    start = vocoder.vocoder("stft")[0].state_dict()
    if weights is None:
        return vocoder.train_vocoder({"loss": "stft", "steps": steps}, start)
    adv, fm = weights
    config = {"loss": "gan", "steps": steps, "lambda_adv": adv, "lambda_fm": fm}
    return vocoder.train_vocoder(config, start)


def contrast(x, alignment):
    """Median over vowel frames of the spread, 90th to 10th percentile in dB, below 1 kHz."""
    db = 20 * np.log10(np.abs(audio.stft(x))[3:33] + 1e-9)
    frames = [k for p, s, e in alignment if p in speech.VOWELS
              for k in range(round(100 * s) + 1, round(100 * e))]
    spread = np.percentile(db[:, frames], 90, 0) - np.percentile(db[:, frames], 10, 0)
    return float(np.median(spread))


# The training runs: about 4 and 17 minutes, once, then from the cache.
def load(name, *args):
    model = vocoder.Generator()
    model.load_state_dict(trained(__file__, name, 2000, *args)["state"])
    return model.eval()


def load_gan():
    """The chapter's GAN vocoder: adversarial and feature-matching weights 0.1 and 0.2."""
    return load("gan_light", [0.1, 0.2])


if __name__ == "__main__":
    full, run = vocoder.vocoder("gan")  # lab.vocoder's weights, 1 and 2
    light = trained(__file__, "gan_light", 2000, [0.1, 0.2])["log"]
    print("step   spectral convergence: weights 1 and 2   weights 0.1 and 0.2")
    for a, b in zip(run["log"][4::5], light[4::5], strict=True):
        print(f"{a[0]:4d}   {a[3]:35.3f}   {b[3]:19.3f}")
    models = {"STFT loss, 5,000 steps": load("stft_more"), "GAN, weights 1 and 2": full,
              "GAN, weights 0.1 and 0.2": load_gan()}
    print("generator                 spectral conv.  log-mel error  above 4 kHz  harmonic spread")
    for name, model in models.items():
        s = vocoder.scores(lambda x, m=model: vocoder.synthesize(m, x))
        c = np.mean([contrast(vocoder.synthesize(model, u.wave), u.alignment)
                     for u in vocoder.VALIDATION])
        print(f"{name:<24}  {s['sc']:14.3f}  {s['mel']:13.2f}  {s['high_db']:+8.1f} dB"
              f"  {c:12.1f} dB")
    c = np.mean([contrast(u.wave.astype(np.float64), u.alignment)
                 for u in vocoder.VALIDATION])
    print(f"{'the original':<24}  {'':14}  {'':13}  {'':11}  {c:12.1f} dB")
    wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S1"], seed=0)
    info = audio.write_wav(audio.sound_path("10-neural-vocoders", "gan.wav"),
                           vocoder.synthesize(models["GAN, weights 0.1 and 0.2"],
                                              wave.astype(np.float64)))
    print(f"wrote gan.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
