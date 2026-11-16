"""Exercise 6: the events model of s04 sampled at temperatures 0.5, 0.8, 1.0 and 1.3, 200 tunes
each: the share well formed, the music tests, and how many distinct tunes come out."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import gen  # noqa: E402
import lms  # noqa: E402

if __name__ == "__main__":
    model = lms.lm("events")[0]
    print("temperature   well formed   key     beat    cadence   all three   distinct")
    for t in (0.5, 0.8, 1.0, 1.3):
        samples = [gen.sample_events(model, 1000 + i, temperature=t) for i in range(200)]
        formed, r = gen.score_events(samples)
        distinct = len({tuple(s) for s in samples})
        print(f"{t:11.1f}   {formed:10.1f}%  {r[0]:5.1f}%  {r[1]:5.1f}%  {r[2]:6.1f}%"
              f"   {r[3]:8.1f}%   {distinct:5d}/200")
