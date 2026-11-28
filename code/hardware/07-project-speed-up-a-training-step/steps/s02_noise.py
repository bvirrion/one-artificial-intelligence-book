"""The baseline against itself: two identical setups in an interleaved benchmark. Whatever the
ratio's interval spans here is the noise floor every change must clear."""
from lab.timing import interleave, ratio_interval
from project import Setup

a, b = Setup(), Setup()
runs = interleave({"a": a.step, "b": b.step}, rounds=25, repeat=10, warmup=5)
ratio, low, high = ratio_interval(runs["a"], runs["b"])
print(f"a {runs['a'].median * 1e3:.1f} ms, b {runs['b'].median * 1e3:.1f} ms")
print(f"b / a: {ratio:.3f}, 95% interval [{low:.3f}, {high:.3f}]")
