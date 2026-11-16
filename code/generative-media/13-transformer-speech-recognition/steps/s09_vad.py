"""An energy-based voice activity detector in front of the encoder-decoder: 10 ms frames 10 dB
above the clip's quietest tenth count as speech; a clip with under 0.2 s of them is skipped."""
import numpy as np
from lab import asr
from s04_greedy_ar import TEST, transcribe
from s08_silence import noise_clips


def has_speech(wave, margin_db=10.0, min_seconds=0.2):
    frames = np.asarray(wave, dtype=np.float64)[:len(wave) // 160 * 160].reshape(-1, 160)
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    return np.sum(db > np.percentile(db, 10) + margin_db) * 0.01 >= min_seconds


if __name__ == "__main__":
    model, _ = asr.seq2seq("s2s")
    clips = noise_clips()
    speech_waves = [u.wave for u in TEST[:50]]
    kept_noise = [c for c in clips if has_speech(c)]
    kept_speech = [w for w in speech_waves if has_speech(w)]
    raw = transcribe(model, clips)
    print(f"noise clips: {sum(bool(t) for t in raw)} of {len(clips)} transcribed without"
          f" the detector; the detector passes {len(kept_noise)}")
    gated = [t if has_speech(c) else "" for c, t in zip(clips, raw, strict=True)]
    print(f"  with it: {sum(bool(t) for t in gated)} of {len(clips)} transcribed")
    print(f"speech clips: the detector passes {len(kept_speech)} of {len(speech_waves)}")
