"""Exercise 4: the encoder cache's hit rate as images repeat more or less, for three cache sizes."""
import runpy
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s06_cache.py"), run_name="exercise")
for skew in (0.6, 1.1, 1.6):
    requests = st["trace"](skew=skew)
    hits = []
    for capacity in (10, 100, 500):
        cache = st["EncoderCache"](capacity)
        for image in requests:
            cache.get(image, encode=lambda image: None)
        hits.append(cache.hits / len(requests))
    print(f"skew {skew}: {len(set(requests)):5,} distinct images; hits at 10, 100, 500 entries:"
          f" {hits[0]:6.1%} {hits[1]:6.1%} {hits[2]:6.1%}")
