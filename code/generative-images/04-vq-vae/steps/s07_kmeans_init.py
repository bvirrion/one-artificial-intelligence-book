import sys
from pathlib import Path

import torch
from s01_quantise import lloyd
from s05_train import VQVAE, fashion, save, train, trained
from s06_collapse import usage

HERE = Path(__file__).resolve()


def kmeans_at(warmup=200, images=400, iterations=10):
    """A hook: at step `warmup`, rerun the codebook as k-means on fresh encoder outputs."""
    x = fashion()[0][:images]

    def every(model, step, batch):
        if step == warmup:
            with torch.no_grad():
                z = model.vectors(x)
                start = z[torch.randperm(len(z), generator=torch.Generator().manual_seed(0))]
                model.codebook.copy_(lloyd(z, start[:len(model.codebook)], iterations))
    return every


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    save(HERE, "kmeans", *train(VQVAE(), fashion()[0], every=kmeans_at()), Path(sys.argv[3]))
elif __name__ == "__main__":
    model, _ = trained(HERE, "kmeans")
    error, used, perplexity = usage(model, fashion()[1])
    print(f"k-means at step 200: test error {error:.4f}; codes used {used} of 512;"
          f" perplexity {perplexity:.1f}")
