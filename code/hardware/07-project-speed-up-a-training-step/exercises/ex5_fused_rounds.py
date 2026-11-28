"""Fused AdamW against the baseline three times, with 60 rounds each: does more measuring decide
what s05's 25 rounds left open?"""
import common  # noqa: F401
from acceptance import FLOOR, speed, verdict
from project import Setup

print(f"noise floor {FLOOR:.3f}")
for trial in range(3):
    ratio, low, high = speed(Setup(adamw={"fused": True}), rounds=60)
    print(f"trial {trial + 1}: fused / baseline {ratio:.3f} [{low:.3f}, {high:.3f}]: "
          f"{verdict(low, high)}")
