"""A million people, a rare condition, and a good test. The numbers are illustrative."""
import numpy as np

rng = np.random.default_rng(0)
n = 1_000_000
ill = rng.random(n) < 0.001
positive = np.where(ill, rng.random(n) < 0.99, rng.random(n) < 0.01)
print("people who are ill:", ill.sum())
print("people who test positive:", positive.sum())
print("positive and ill:", (positive & ill).sum())
print(f"share of the positives who are ill: {(positive & ill).sum() / positive.sum():.4f}")
