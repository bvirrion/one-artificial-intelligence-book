"""The vocoder on chunks of 32 frames (320 ms), so the first sound needs only the first chunk.
Without overlap each chunk starts from silence and the joins click; with overlap each chunk
sees its neighbours' frames and the joins are cross-faded. Error against the whole-utterance
vocoding, within 5 ms of a join and elsewhere."""

import numpy as np
import rt
from lab import audio

if __name__ == "__main__":
    rt.warm_up()
    mel = rt.synthesize("cavefe maho mala repohu.")
    ref = rt.vocode(mel)
    near = np.zeros(mel.shape[1] * audio.HOP, bool)
    for j in range(32, mel.shape[1], 32):
        near[j * audio.HOP - 80 : j * audio.HOP + 80] = True
    n = min(len(ref), len(near))
    rms = np.sqrt(np.mean(ref[:n] ** 2))
    print(f"{mel.shape[1]} frames, joins every 32; whole-utterance RMS {rms:.3f}")
    print("overlap frames   error near joins   elsewhere   first chunk s")
    for overlap in (0, 4, 8):
        out, t = rt.clock(rt.vocode_chunks, mel, 32, overlap)
        err = np.abs(out[:n] - ref[:n])
        first = rt.clock(rt.vocode, mel[:, : 32 + overlap])[1]
        print(f"{overlap:14d}   {err[near[:n]].mean():16.4f}   {err[~near[:n]].mean():9.4f}"
              f"   {first:13.4f}")
        audio.write_wav(audio.sound_path("17-real-time-voice", f"chunks_{overlap}.wav"), out)
