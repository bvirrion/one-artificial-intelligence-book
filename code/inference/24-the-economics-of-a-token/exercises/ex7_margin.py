"""Exercise 24.7: a hypothetical service sells the 6.7B model, served on rented H100s, at $0.10
a million input tokens and $0.50 a million output tokens, on the chat mix (3.3 input tokens
for each output token). Its margin over a grid of the uncertain inputs, as a range."""
import itertools

from common import step

s = step("s10_sensitivity.py")
c = step("s08_cache.py")
h100 = s["gpus"]()["H100 SXM"]
RATIO, PIN, POUT = 3.3, 0.10, 0.50
revenue = RATIO * PIN + POUT  # dollars for 3.3 million input and 1 million output tokens
margins = []
for u, bw, ctx, mfu in itertools.product((0.172, 0.263, 0.49), (0.5, 1.0), (500, 1000, 4000),
                                         (0.3, 0.5)):
    cost = s["cost"](utilisation=u, bandwidth=bw, context=ctx)
    cost += RATIO * c["prefill_per_million"](h100, mfu) / u
    margins.append((cost, u, bw, ctx, mfu))
low, high = min(margins), max(margins)
print(f"revenue ${revenue:.2f} for 3.3 M input and 1 M output tokens")
for name, m in (("lowest", low), ("highest", high)):
    print(f"{name:7} cost ${m[0]:6.2f}: utilisation {m[1]}, bandwidth {m[2]}, "
          f"context {m[3]}, prefill at {m[4]:.0%} of peak")
print(f"cases with a loss: {sum(m[0] > revenue for m in margins)} of {len(margins)}")
