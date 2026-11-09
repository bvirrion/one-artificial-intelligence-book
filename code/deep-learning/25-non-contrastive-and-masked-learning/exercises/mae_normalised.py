"""Exercise 6: the MAE rebuilding each hidden patch standardised by its own mean and spread."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s08_mae  # noqa: E402
from cached import cached  # noqa: E402
from s02_simsiam import DEFAULT  # noqa: E402
from s08_mae import probe, textures  # noqa: E402

plain = s08_mae.mae_loss


def standardised(rebuilt, tokens, hidden, hidden_only=True):
    mean, spread = tokens.mean(2, keepdim=True), tokens.std(2, keepdim=True)
    return plain(rebuilt, (tokens - mean) / (spread + 1e-6), hidden, hidden_only)


def train():
    s08_mae.mae_loss = standardised
    x, _ = textures(10_000, seed=0)
    config = {**DEFAULT, "lr": 1e-3, "ratio": 0.75, "hidden_only": True}
    nets, losses = s08_mae.mae(config, x, None)
    return {"probe": probe(nets["mae"]), "loss": sum(losses[-25:]) / 25}


if __name__ == "__main__":
    result = cached(__file__, train)
    print(f"standardised patches as targets: loss {result['loss']:.4f}, probe {result['probe']:.3f}")
