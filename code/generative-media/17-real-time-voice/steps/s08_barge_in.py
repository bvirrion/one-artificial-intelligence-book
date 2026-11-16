"""Barge-in: the user starts talking while the system speaks. The microphone hears only the
user (a headset), and the system stops playing at the end of the 10-ms frame in which the
detector fires: 3 active frames in a row. On 40 turns, the user starts 0.5 to 1.3 s into a
system reply; the stop latency is from the user's first sound to the end of playback."""

import numpy as np
import rt
from lab import speech

if __name__ == "__main__":
    reply = rt.system_says(1)
    rng = np.random.default_rng(8)
    stops, missed, early = [], 0, 0
    for i in range(40):
        u = speech.utterance(400 + i, ("S1", "S3")[i % 2], (3, 3))
        onset = 0.5 + 0.02 * i
        mic = rng.normal(0, 10 ** (-60 / 20), len(reply) + len(u.wave))
        at = int(onset * 16000)
        mic[at : at + len(u.wave)] += u.wave
        start = onset + u.words[0][1]
        fired = rt.first_speech(mic)
        if fired is None:
            missed += 1
        elif fired < start:
            early += 1
        else:
            stops.append(fired + rt.FRAME - start)
    stops = np.array(stops)
    print(f"system reply {len(reply) / 16000:.2f} s; 40 barge-ins:"
          f" {missed} missed, {early} early")
    print(f"stop latency: mean {1000 * stops.mean():.0f} ms, max {1000 * stops.max():.0f} ms")
    quiet = rng.normal(0, 10 ** (-60 / 20), 16000 * 60)
    false = "none" if rt.first_speech(quiet) is None else "at least one"
    print(f"false barge-ins in 60 s of room noise at -60 dBFS: {false}")
