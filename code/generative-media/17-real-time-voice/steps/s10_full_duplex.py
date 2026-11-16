"""Two channels at once: the system speaks on one, the user's microphone is the other. On 20
replies the user only says "ma" (a back-channel: I am listening), on 20 others the user cuts
in with a sentence. A half-duplex system stops at the first 30 ms of user sound; a
full-duplex policy keeps talking until the user has spoken for longer. What each one does
to back-channels, to barge-ins, and how long both talk at once."""

import numpy as np
import rt
from lab import speech


def channels(i):
    """(system wave, user microphone, user's start s, is it a barge-in)."""
    played = rt.system_says(700 + i)
    mic = np.random.default_rng(i).normal(0, 1e-3, len(played) + 3 * 16000)
    barge = i % 2 == 1
    if barge:
        u = speech.utterance(800 + i, ("S1", "S3")[i % 4 // 2], (3, 3))
        wave, start = u.wave, 1.0 + u.words[0][1]
    else:
        wave, align = speech.synthesize(["m", "a"], speech.BY_NAME["S3"], seed=i)
        start = 1.0 + align[0][1]
    mic[16000 : 16000 + len(wave)] += wave
    return played, mic, start, barge


if __name__ == "__main__":
    calls = [channels(i) for i in range(40)]
    sound = np.mean([rt.active(c[1]).sum() for c in calls[::2]]) * rt.FRAME
    print(f"back-channel 'ma': {sound:.2f} s of sound")
    print("stop after ms   ma stops it   barge-in stops it   delay ms   both talk s")
    for need in (3, 10, 20, 30):
        stopped_mm, delays, overlap = 0, [], []
        for played, mic, start, barge in calls:
            fired = rt.first_speech(mic, need)
            end = len(played) / 16000
            end = end if fired is None else min(fired + rt.FRAME, end)
            user = rt.active(mic)[: int(end / rt.FRAME)]
            overlap.append(user.sum() * rt.FRAME)
            if fired is not None and not barge:
                stopped_mm += 1
            if fired is not None and barge:
                delays.append(fired + rt.FRAME - start)
        print(f"{10 * need:13d}   {stopped_mm:8d}/20   {len(delays):14d}/20"
              f"   {1000 * np.mean(delays):8.0f}   {np.mean(overlap):11.2f}")
