"""The GAN vocoder on speaker S6, whose voice it never heard, and on the five it trained on."""
import numpy as np
from lab import audio, speech, vocoder
from s09_discriminator import load_gan

gan = load_gan()
print("speaker   pitch   spectral convergence   log-mel error   above 4 kHz")
for speaker in (*speech.TRAIN_SPEAKERS, speech.HELD_OUT_SPEAKER):
    tests = speech.corpus(8, seed=5, speakers=(speaker,))
    s = vocoder.scores(lambda x: vocoder.synthesize(gan, x), tests)
    tag = "held out" if speaker is speech.HELD_OUT_SPEAKER else ""
    print(f"{speaker.name:<7}  {speaker.f0:4.0f} Hz  {s['sc']:20.3f}  {s['mel']:14.2f}"
          f"  {s['high_db']:+10.1f} dB  {tag}".rstrip())
wave, _ = speech.synthesize(speech.read("sa mele lio pu"), speech.BY_NAME["S6"], seed=0)
info = audio.write_wav(audio.sound_path("10-neural-vocoders", "gan_s6.wav"),
                       vocoder.synthesize(gan, wave.astype(np.float64)))
print(f"wrote gan_s6.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
