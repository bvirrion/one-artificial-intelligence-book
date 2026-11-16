"""Exercise 5: start the codebook as N(0, 1) instead of +-1/K, with no other fix."""
import sys
from pathlib import Path

import _path  # noqa: F401
import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from s05_train import VQVAE, fashion, train
from s06_collapse import usage

HERE = Path(__file__).resolve()
STEM = "gi04-init-" + fingerprint(HERE, HERE.parents[1] / "steps" / "s05_train.py")

if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    model = VQVAE()
    with torch.no_grad():
        model.codebook.normal_(generator=torch.Generator().manual_seed(0))
    model, log = train(model, fashion()[0])
    atomic_save(model.state_dict(), Path(sys.argv[2]) / f"{STEM}.pt")
    atomic_json(log, Path(sys.argv[2]) / f"{STEM}.json")
elif __name__ == "__main__":
    tx, vx = fashion()
    with torch.no_grad():
        z = VQVAE().vectors(tx[:400])
    print(f"untrained encoder outputs: norm {z.norm(dim=1).median():.3f} (median);"
          f" codebook +-1/512: norm about {(16 / 3) ** 0.5 / 512:.4f}")
    cache = cached_run(STEM, [sys.executable, str(HERE), "--train", str(cache_dir())])
    model = VQVAE()
    model.load_state_dict(torch.load(cache / f"{STEM}.pt"))
    error, used, perplexity = usage(model.eval(), vx)
    print(f"N(0, 1) codebook: test error {error:.4f}; codes used {used} of 512;"
          f" perplexity {perplexity:.1f}")
