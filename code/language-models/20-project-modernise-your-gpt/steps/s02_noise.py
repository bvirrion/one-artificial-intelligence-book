import itertools
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import floor, null_gains, run  # noqa: E402

plain = [run((), s)["val"] for s in range(1, 11)]
redraw = [run(("redraw",), s)["val"] for s in range(1, 11)]
d = null_gains()  # plain minus redraw, seed by seed: the null change's "gain"
print("seed   plain   redraw    gain")
for s, (a, b, g) in enumerate(zip(plain, redraw, d, strict=True), 1):
    print(f"{s:4d}  {a:.4f}  {b:.4f}  {g:+.4f}")
mean, sd = statistics.mean(plain), statistics.stdev(plain)
spread = max(plain) - min(plain)
print(f"plain over ten seeds: mean {mean:.4f}, sd {sd:.4f}, range {spread:.4f}")
seconds = [run(c, s)["seconds"] for c in ((), ("redraw",)) for s in range(1, 11)]
print(f"laptop seconds a run, same model and recipe: {min(seconds):.0f} to {max(seconds):.0f}")
print(f"null gains: mean {statistics.mean(d):+.4f}, sd {statistics.stdev(d):.4f}")
F = floor(d)
print(f"floor = 2 sd / sqrt(3) = {F:.4f}")
triples = [statistics.mean(t) for t in itertools.combinations(d, 3)]
false = sum(m > F for m in triples)
print(f"false accepts over the {len(triples)} triples of seeds: {false}"
      f" ({false / len(triples):.1%})")
