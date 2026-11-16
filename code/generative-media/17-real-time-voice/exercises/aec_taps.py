"""Exercise 5: the echo canceller of s09, kept and with the double-talk hold, with a filter of
200, 400 or 800 taps (12.5, 25 or 50 ms), for a room whose echo lasts 50 ms."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import rt  # noqa: E402
from s09_echo import cancel, trial  # noqa: E402

if __name__ == "__main__":
    print("taps   false barge-ins   real barge-ins heard")
    for taps in (200, 400, 800):
        w = np.zeros(taps)
        cancel(*trial(99, False)[:2], w)
        false = sum(rt.first_speech(cancel(*trial(i, False)[:2], w, hold=True)) is not None
                    for i in range(20))
        heard = 0
        for i in range(20):
            mic, played, start = trial(i, True)
            fired = rt.first_speech(cancel(mic, played, w, hold=True))
            heard += fired is not None and fired >= start
        print(f"{taps:4d}   {false:9d}/20   {heard:14d}/20")
