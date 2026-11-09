"""Exercise 1: the parameters of the encoder and of the head, layer by layer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s02_matrix import encoder, head  # noqa: E402

if __name__ == "__main__":
    for name, model in (("encoder", encoder()), ("head", head())):
        sizes = [sum(p.numel() for p in layer.parameters()) for layer in model]
        print(name, [s for s in sizes if s], sum(sizes))
