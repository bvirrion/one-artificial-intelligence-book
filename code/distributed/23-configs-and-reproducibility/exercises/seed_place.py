"""Exercise 4: the change the chapter left out, a seed in the wrong place. The model is built before the seed is set,
so its first weights come from the generator PyTorch seeds at random in each new process."""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import tiny  # noqa: E402
from lab.data import load_sample  # noqa: E402
from lab.model import TinyGPT  # noqa: E402

if len(sys.argv) > 1:  # the child: tiny.train, with the model built before the seed
    wrong = sys.argv[1] == "wrong"
    if sys.argv[1] == "wrong":
        built = TinyGPT(load_sample()[0].vocab_size, d=32, block_size=32)  # before tiny.train seeds
        tiny.TinyGPT = lambda *args, **kwargs: built
    print(json.dumps(tiny.train(tiny.TrainConfig(lr=0.01))))
    sys.exit()

for place in ("right", "right", "wrong", "wrong", "wrong"):
    out = subprocess.run([sys.executable, __file__, place], capture_output=True, text=True, check=True,
                         env={**os.environ, **tiny.PINNED}).stdout
    val, weights = json.loads(out)
    print(f"seed in the {place} place: val {val:.4f}  weights {weights}")
