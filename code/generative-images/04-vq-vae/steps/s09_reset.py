import sys
from pathlib import Path

import torch
from s01_quantise import quantise
from s05_train import STEPS, VQVAE, fashion, save, train, trained
from s06_collapse import usage

HERE = Path(__file__).resolve()


def reset_dead(every_steps=200, stop=STEPS - 500, seed=0):
    """A hook: a code unused for `every_steps` steps moves onto a random encoder output."""
    g, seen = torch.Generator().manual_seed(seed), {}

    def every(model, step, batch):
        with torch.no_grad():
            z = model.vectors(batch)
            idx = quantise(z, model.codebook)[1]
            used = seen.setdefault("used", torch.zeros(len(model.codebook), dtype=torch.bool))
            used[idx] = True
            if step % every_steps == 0 and step <= stop:
                dead = (~used).nonzero().flatten()
                pick = torch.randint(len(z), (len(dead),), generator=g)
                model.codebook[dead] = z[pick]
                used.zero_()
    return every


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    save(HERE, "reset", *train(VQVAE(), fashion()[0], every=reset_dead()), Path(sys.argv[3]))
elif __name__ == "__main__":
    model, _ = trained(HERE, "reset")
    error, used, perplexity = usage(model, fashion()[1])
    print(f"dead codes reset: test error {error:.4f}; codes used {used} of 512;"
          f" perplexity {perplexity:.1f}")
