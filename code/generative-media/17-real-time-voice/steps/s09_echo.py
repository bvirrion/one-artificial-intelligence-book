"""The system hears itself: without a headset, the microphone picks up the loudspeaker
through the room. On 40 replies with no user at all, how often does the barge-in detector
fire on the system's own voice; then after echo cancellation, an NLMS filter that learns the
room from the known loudspeaker signal and subtracts its estimate; and whether 40 real
barge-ins, the user starting 1 s into the reply, are still heard."""

import numpy as np
import rt
from lab import speech


def cancel(mic, played, w, mu=0.5, hold=False):
    """Normalised LMS: predict the echo from the last len(w) played samples, subtract it, and
    move the filter w (in place) toward what is left. With hold, a Geigel detector stops
    learning for 50 ms whenever the microphone is louder than half the recent playback:
    someone else is talking, and what is left is not echo."""
    taps, wait = len(w), 0
    x = np.concatenate([np.zeros(taps - 1), played])
    out = np.empty_like(mic)
    for n in range(len(mic)):
        recent = x[n : n + taps][::-1]
        out[n] = mic[n] - w @ recent
        if hold and abs(mic[n]) > 0.5 * np.abs(recent).max():
            wait = 800
        if wait:
            wait -= 1
        else:
            w += mu * out[n] * recent / (recent @ recent + 1e-6)
    return out


def trial(i, user):
    """(microphone, played, user's first sound in s or None): one reply in the same room."""
    played = rt.system_says(500 + i)
    rng = np.random.default_rng(i)
    mic = rt.room(played) + rng.normal(0, 10 ** (-60 / 20), len(played))
    start = None
    if user:
        u = speech.utterance(600 + i, ("S1", "S3")[i % 2], (2, 2))
        at = 16000
        mic[at : at + len(u.wave)] += u.wave[: len(mic) - at]
        start = 1.0 + u.words[0][1]
    return mic, played, start


def run(name):
    """(false barge-ins, delays of the real barge-ins heard) over 40 + 40 replies."""
    w = np.zeros(800)
    if name.startswith("NLMS, kept"):  # the filter learned the room on an earlier reply
        cancel(*trial(99, False)[:2], w)
    false, heard = 0, []
    for user in (False, True):
        for i in range(40):
            if name == "NLMS, new":
                w[:] = 0
            mic, played, start = trial(i, user)
            if name != "none":
                mic = cancel(mic, played, w, hold=name.endswith("hold"))
            fired = rt.first_speech(mic)
            if not user:
                false += fired is not None
            elif fired is not None and fired >= start:
                heard.append(fired - start)
    return false, heard


if __name__ == "__main__":
    print("echo handling      false barge-ins   real barge-ins heard   mean delay ms")
    for name in ("none", "NLMS, new", "NLMS, kept", "NLMS, kept, hold"):
        false, heard = run(name)
        delay = f"{1000 * np.mean(heard):13.0f}" if heard else "            -"
        print(f"{name:<16}   {false:9d}/40   {len(heard):14d}/40   {delay}")
