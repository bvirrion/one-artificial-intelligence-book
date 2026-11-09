"""Exercise 8: how many buckets a histogram needs to give any quantile from 1 ms to 10 s to within 5 per cent:
linear buckets against buckets that grow by a constant factor."""
import math

low, high, error = 1.0, 10_000.0, 0.05
linear = math.ceil((high - low) / (low * error))  # the width must be 5 % of the smallest value
geometric = math.ceil(math.log(high / low) / math.log(1 + error))
print(f"linear buckets of {low * error:.2f} ms: {linear:,}")
print(f"buckets growing by {1 + error:.2f} each: {geometric}")
