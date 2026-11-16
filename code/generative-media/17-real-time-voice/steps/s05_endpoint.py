"""Knowing when the user has finished: a detector that declares the turn over after 200, 500
or 800 ms of silence, on 40 fluent turns and 40 turns with a 600-ms pause after the second
word. How often it cuts the user off, and how long it waits after a real end."""

import numpy as np
import rt

if __name__ == "__main__":
    print("silence ms   turns      cut off   mean wait after the end s")
    for silence in (200, 500, 800):
        for name, pause in (("fluent", 0), ("pausing", 600)):
            cut, waits = 0, []
            for i in range(40):
                wave, _, end = rt.turn(200 + i, ("S1", "S3")[i % 2], pause)
                at = rt.endpoint(wave, silence) * rt.FRAME
                if at < end:
                    cut += 1
                else:
                    waits.append(at - end)
            wait = f"{np.mean(waits):10.3f}" if waits else "         -"
            print(f"{silence:10d}   {name:<8} {cut:4d}/40   {wait}")
