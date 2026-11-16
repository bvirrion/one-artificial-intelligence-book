"""Exercise 6: an endpoint that listens to the words. After 200 ms of silence, read what was
said so far: three words or more and the turn is over; fewer and wait for 800 ms. On the
200 turns of s11, one in four with a 600-ms pause after the second word."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import rt  # noqa: E402


def smart(wave):
    """Seconds at which the turn is declared over."""
    act, quiet, seen = rt.active(wave), 0, False
    for i, a in enumerate(act):
        seen, quiet = seen or a, 0 if a else quiet + 1
        if seen and quiet == 20:
            words = rt.recognise(wave[: (i + 1) * 160]).split()
            if len(words) >= 3:
                return (i + 1) * rt.FRAME
        if seen and quiet == 80:
            return (i + 1) * rt.FRAME
    return None


if __name__ == "__main__":
    for name, rule in (("silence 800", lambda w: rt.endpoint(w, 800) * rt.FRAME),
                       ("silence 200", lambda w: rt.endpoint(w, 200) * rt.FRAME),
                       ("words, 200 or 800", smart)):
        waits, cut = [], 0
        for i in range(200):
            wave, _, end = rt.turn(900 + i, ("S1", "S3")[i % 2], 600 * (i % 4 == 0), (3, 6))
            at = rule(wave)
            cut += at < end
            waits.append(max(at - end, 0))
        print(f"{name:<18} cut off {cut:3d}/200   mean wait {np.mean(waits):.3f} s"
              f"   95th percentile {np.percentile(waits, 95):.3f} s")
