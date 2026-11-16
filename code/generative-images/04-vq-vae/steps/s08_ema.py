import sys
from pathlib import Path

import torch
from s01_quantise import quantise
from s05_train import VQVAE, fashion, save, train, trained
from s06_collapse import usage

HERE = Path(__file__).resolve()


def ema_codebook(gamma=0.99, eps=1e-5):
    """A hook that sets each code to a running mean of the encoder outputs it wins."""
    state = {}

    def every(model, step, batch):
        with torch.no_grad():
            z = model.vectors(batch)
            _, idx = quantise(z, model.codebook)
            onehot = torch.nn.functional.one_hot(idx, len(model.codebook)).float()
            if not state:
                state["n"], state["m"] = torch.ones(len(model.codebook)), model.codebook.clone()
            state["n"] = gamma * state["n"] + (1 - gamma) * onehot.sum(0)
            state["m"] = gamma * state["m"] + (1 - gamma) * onehot.T @ z
            n = state["n"]
            n = (n + eps) / (n.sum() + len(n) * eps) * n.sum()  # no division by zero
            model.codebook.copy_(state["m"] / n[:, None])
    return every


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    model = VQVAE()
    save(HERE, "ema", *train(model, fashion()[0], codebook_term=False, every=ema_codebook()),
         Path(sys.argv[3]))
elif __name__ == "__main__":
    model, _ = trained(HERE, "ema")
    error, used, perplexity = usage(model, fashion()[1])
    print(f"EMA codebook: test error {error:.4f}; codes used {used} of 512;"
          f" perplexity {perplexity:.1f}")
