"""Weekend problem: the four vocoders of s11 on 6 utterances of the held-out speaker S6 and on 6
of the training speakers: log-mel error and vowel accuracy (no timing; s11 has the times)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
from lab import audio, speech, vocoder  # noqa: E402
from s03_mulaw import mulaw_decode  # noqa: E402
from s04_tiny_wavenet import load  # noqa: E402
from s05_ar_cost import generate  # noqa: E402
from s09_discriminator import load_gan  # noqa: E402

wavenet, stft, gan = load()[0], vocoder.vocoder("stft")[0], load_gan()
pinv = np.linalg.pinv(audio.mel_filterbank())
vocoders = {
    "Griffin-Lim, 100": lambda x: audio.griffin_lim(
        np.maximum(pinv @ np.exp(audio.log_mel(x)), 0), 100, length=len(x)),
    "WaveNet": lambda x: mulaw_decode(generate(wavenet, vocoder.features(x), len(x))[0]),
    "STFT-loss generator": lambda x: vocoder.synthesize(stft, x),
    "GAN vocoder": lambda x: vocoder.synthesize(gan, x),
}
rule = vocoder.VowelRule()
sets = {"training speakers": speech.corpus(6, seed=8),
        "S6": speech.corpus(6, seed=8, speakers=(speech.HELD_OUT_SPEAKER,))}
print("vocoder               speakers            log-mel error   vowels right")
for name, rebuild in vocoders.items():
    for label, tests in sets.items():
        mel, right, frames = [], 0, 0
        for u in tests:
            x = u.wave.astype(np.float64)
            y = np.asarray(rebuild(x))[:len(x)]
            mel.append(np.abs(audio.log_mel(x) - audio.log_mel(y)).mean())
            r, n = rule.right(y, u.alignment)
            right, frames = right + r, frames + n
        print(f"{name:<20}  {label:<18}  {np.mean(mel):13.2f}  {100 * right / frames:12.1f}%")
for label, tests in sets.items():
    right, frames = np.sum([rule.right(u.wave, u.alignment) for u in tests], axis=0)
    print(f"originals, {label}: vowels right {100 * right / frames:.1f}% of {frames} frames")
