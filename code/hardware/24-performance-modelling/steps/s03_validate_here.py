"""s02's model against the clock: six shapes of the GPT, each step timed in five interleaved
rounds of three, and the measured time over the predicted one. Measured on the laptop."""
from lab.perfmodel import gpt_ops
from lab.timing import interleave
from laptop import laptop, shape, trainer

SHAPES = [(64, 2, 2, 16, 64), (128, 4, 4, 8, 128), (96, 4, 3, 16, 64),  # d, heads, layers, B, T
          (128, 4, 2, 32, 64), (64, 2, 4, 8, 128), (192, 4, 2, 8, 64)]
hw = laptop()
runs = interleave({s: trainer(*shape(*s)) for s in SHAPES}, rounds=5, repeat=3)
print("shape: d heads layers B T   predicted    measured [q10, q90]       measured/predicted")
for s in SHAPES:
    predicted, t = hw.compute_time(gpt_ops(*shape(*s))), runs[s]
    print(f"{' '.join(map(str, s)):18}{predicted * 1e3:9.2f} ms {t.ms(2):27}"
          f"{t.median / predicted:6.2f}")
