"""The data: the first 0.96 s of sentences from lab.speech's six voices, each also rebuilt by
chapter 10's GAN vocoder; how far each fake is from its real clip, sample by sample and in
log-mel, and how much of each log-mel image sits at the floor of the log, digital silence."""
import numpy as np
from detect import clips
from lab import audio

if __name__ == "__main__":
    for split in ("train", "test"):
        c = clips("gan", split)
        print(f"{split:<5}  {len(c['real'])} real and {len(c['fake'])} fake clips of"
              f" {c['real'].shape[1] / audio.SR:.2f} s")
    c = clips("gan", "test")
    pairs = [(r.numpy(), f.numpy()) for r, f in zip(c["real"], c["fake"], strict=True)]
    snr = [audio.snr_db(r, f) for r, f in pairs]
    mel = [np.abs(audio.log_mel(r) - audio.log_mel(f)).mean() for r, f in pairs]
    print(f"fake against real: SNR {np.mean(snr):.1f} dB, log-mel distance {np.mean(mel):.2f}")
    floor = np.log(audio.FLOOR) + 1e-6
    for kind in ("real", "fake"):
        silent = np.mean([(audio.log_mel(w.numpy()) <= floor).mean() for w in c[kind]])
        print(f"{kind}: {100 * silent:.1f}% of log-mel cells at the floor")
