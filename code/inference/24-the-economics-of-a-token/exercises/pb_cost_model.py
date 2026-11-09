"""Problem of chapter 24: a cost model of one service, the 6.7B model on rented H100s serving
the chat mix (3.3 input tokens for each output token, 61.5 % of prompt blocks cacheable),
from the hardware's bound to a cost a million tokens with a range and a ranking."""
from common import step

s = step("s10_sensitivity.py")
c = step("s08_cache.py")
h100 = s["gpus"]()["H100 SXM"]
RATIO, HIT = 3.3, 0.615


def per_million_tokens(utilisation=0.263, bandwidth=1.0, context=1000, mfu=0.5, hit=HIT):
    """Dollars a million tokens of the mix, input and output together."""
    out = s["cost"](utilisation=utilisation, bandwidth=bandwidth, context=context)
    inp = RATIO * (1 - hit) * c["prefill_per_million"](h100, mfu) / utilisation
    return (out + inp) / (RATIO + 1)


full = s["cost"](utilisation=1.0)
print(f"I.   bound at 100 %: ${full:.3f} a million output tokens")
print(f"II.  at the autoscaled fleet's 26.3 %: ${s['cost']():.3f}")
print(f"III. a million tokens of the mix: ${per_million_tokens():.3f}; "
      f"without the cache ${per_million_tokens(hit=0):.3f}")
RANGES = {"utilisation": (0.172, 0.49), "bandwidth": (0.5, 1.0), "context": (500, 4000),
          "mfu": (0.3, 0.7), "hit": (0.3, 0.8)}
lo = per_million_tokens(0.49, 1.0, 500, 0.7, 0.8)
hi = per_million_tokens(0.172, 0.5, 4000, 0.3, 0.3)
print(f"IV.  range ${lo:.3f} to ${hi:.3f}; ranked by swing:")
swing = {k: abs(per_million_tokens(**{k: b}) - per_million_tokens(**{k: a}))
         for k, (a, b) in RANGES.items()}
for k in sorted(swing, key=swing.get, reverse=True):
    print(f"     {k:11} ${swing[k]:.3f}")
