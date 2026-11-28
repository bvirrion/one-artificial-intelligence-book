"""Exercise 24.4: predict a shape the model has not seen, then time it: d 160, 4 heads, 3
layers, batch 8 of 96 tokens. Measured on the laptop."""
import common  # noqa: F401
from fitted import fitted
from lab.perfmodel import gpt_ops
from lab.timing import measure
from laptop import shape, trainer

s = (160, 4, 3, 8, 96)
predicted = fitted().compute_time(gpt_ops(*shape(*s)))
print(f"predicted {predicted * 1e3:.2f} ms")
t = measure(trainer(*shape(*s)), repeat=15, warmup=3)
print(f"measured  {t.ms(2)}; error {predicted / t.median - 1:+.1%}")
