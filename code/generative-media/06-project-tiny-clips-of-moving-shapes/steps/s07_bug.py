"""A planted bug: captions shuffled within each training batch. The loss does not see it."""
import random

from s01_spec import acceptance
from s02_data import SEEN
from s04_train import generate, load, run
from s05_sample import real_set

if __name__ == "__main__":
    words = [c for c in SEEN for _ in range(64)]
    for name in ("model", "shuffled"):
        losses = run(name)["losses"]
        vae, model, scale = load(name)
        agree = acceptance(generate(vae, model, scale, words), words)["agreement"]
        print(f"{name:>8}: loss over the last 500 steps {sum(losses[-500:]) / 500:.4f}, "
              f"caption agreement {agree:.3f}")
    shuffled = random.Random(0).sample(words, len(words))
    chance = acceptance(real_set(SEEN, 300), shuffled)["agreement"]
    print(f"real clips with the captions shuffled: agreement {chance:.3f}")
