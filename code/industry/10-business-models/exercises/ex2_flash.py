"""Exercise 2: Gemini 2.5 Flash's price change at general availability, by workload: the price per
million tokens at several ratios of input to output tokens, and the ratio at which nothing changes."""
PREVIEW = (0.15, 3.50)   # input, output, $ per million, before the change (the announcement)
GA = (0.30, 2.50)


def per_million(price, ratio):
    """Price of a million tokens made of `ratio` input tokens per output token."""
    return (ratio * price[0] + price[1]) / (ratio + 1)


for ratio in (1, 3, 10, 20):
    a, b = per_million(PREVIEW, ratio), per_million(GA, ratio)
    print(f"{ratio:2} input per output: preview {a:.4f}, GA {b:.4f}, change {b / a - 1:+.1%}")
even = (PREVIEW[1] - GA[1]) / (GA[0] - PREVIEW[0])
print(f"no change at {even:.2f} input tokens per output token")
