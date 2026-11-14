"""Exercise 5: answers of 10, 60, 200 and 600 tokens, at the stand-in's rates, on the parallel
turn at the median latencies: shown when done or streamed, and when a reader who reads five
tokens a second (ASSUMED) reaches the end."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import turn  # noqa: E402
from desk import MEDIAN, parallel  # noqa: E402

READ = 5.0  # tokens a second a person reads
for n in (10, 60, 200, 600):
    turn.TOKENS = n
    spans = turn.turn(MEDIAN, parallel)
    first, done = turn.first_token(spans), spans[-1][3]
    read = first + max((n - 1) * turn.PER_TOKEN, (n - 1) / READ)
    print(f"{n:4} tokens: shown when done {done:6.2f} s; streamed, first word {first:.2f} s;"
          f" read to the end {read:6.2f} s")
