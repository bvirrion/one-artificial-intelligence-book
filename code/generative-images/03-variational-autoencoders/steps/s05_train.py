import json
import sys
from pathlib import Path

import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from lab.vae import MLPVAE, elbo_terms, train_vae
from s01_ae_recall import fashion

HERE = Path(__file__).resolve()
STEPS = 3000


def stem(beta, free_bits, warmup):
    return f"gi03-vae-{beta}-{free_bits}-{warmup}-" + fingerprint(HERE, STEPS)


def make(beta, free_bits, warmup, out):
    log = []
    model = MLPVAE(784, 16)
    train_vae(model, fashion()[0], STEPS, beta=beta, free_bits=free_bits, beta_warmup=warmup,
              log=lambda step, rec, kl: log.append([step, rec, kl]), log_every=500)
    atomic_save(model.state_dict(), out / f"{stem(beta, free_bits, warmup)}.pt")
    atomic_json(log, out / f"{stem(beta, free_bits, warmup)}.json")


def trained(beta=1.0, free_bits=0.0, warmup=0):
    """The MLP VAE, trained once per setting in a pinned subprocess, then loaded."""
    s = stem(beta, free_bits, warmup)
    args = [str(v) for v in (beta, free_bits, warmup)]
    cache = cached_run(s, [sys.executable, str(HERE), "--train", *args, str(cache_dir())])
    model = MLPVAE(784, 16)
    model.load_state_dict(torch.load(cache / f"{s}.pt"))
    return model.eval(), json.loads((cache / f"{s}.json").read_text())


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    beta, free_bits, warmup = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    make(beta, free_bits, warmup, Path(sys.argv[5]))
elif __name__ == "__main__":
    model, log = trained()
    print("step  reconstruction  KL   (nats per image, on one training batch)")
    for step, rec, kl in log:
        print(f"{step:4d}  {rec:14.1f}  {kl:4.1f}")
    _, _, vx, _ = fashion()
    with torch.no_grad():
        t = elbo_terms(model, vx, torch.Generator().manual_seed(0))
    print(f"test: reconstruction {t['rec']:.1f}, KL {t['kl']:.1f}, ELBO {t['elbo']:.1f}")
