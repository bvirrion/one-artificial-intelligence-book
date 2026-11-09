"""Exercise 4: the translator trained with the causal mask left out, scored both ways."""
from tf_steps import sweep

names = sweep()


class Leaky(names["Transformer"]):
    def decode(self, target_in, memory, memory_mask, causal=True):
        return super().decode(target_in, memory, memory_mask, causal=False)


for label in ("with the mask", "without it"):
    count, seconds, (forced, free, sentences, _) = names["run"](32, 2)
    print(f"{label:13s}: tokens, teacher-forced {forced:.3f}; free: tokens {free:.3f}, sentences {sentences:.3f}")
    names["Transformer"] = Leaky
