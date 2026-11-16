import json
import sys
import time
from pathlib import Path

import torch
from lab.genmetrics import sliced_wasserstein
from lab.runcache import atomic_json, cache_dir, cached_run, fingerprint
from s03_critic import clip
from s05_gp import gradient_penalty
from s06_sn import normalised
from s07_r1 import RING, Z, nonsat_d, nonsat_g, train_gan

HERE, SEEDS = Path(__file__).resolve(), (0, 1, 2)


def wgan_d(penalty=None):
    def loss(D, real, fake, g):
        return D(fake).mean() - D(real).mean() + (penalty(D, real, fake, g) if penalty else 0)
    return loss


def wgan_g(D, fake):
    return -D(fake).mean()


SETUPS = {"non-saturating": lambda s: dict(d_loss=nonsat_d(), g_loss=nonsat_g),
          "WGAN, clipping": lambda s: dict(d_loss=wgan_d(), g_loss=wgan_g,
                                           after_d=clip(0.01)),
          "WGAN-GP": lambda s: dict(d_loss=wgan_d(gradient_penalty), g_loss=wgan_g),
          "spectral norm": lambda s: dict(d_loss=nonsat_d(), g_loss=nonsat_g,
                                          D=normalised(s + 1, 128).train()),
          "R1, 0.1": lambda s: dict(d_loss=nonsat_d(0.1), g_loss=nonsat_g)}


def run_all(out):
    rows, probe = [], torch.randn(4000, Z, generator=torch.Generator().manual_seed(9))
    ring = RING.sample(4000, torch.Generator().manual_seed(8))
    for name, make in SETUPS.items():
        for seed in SEEDS:
            start = time.perf_counter()
            G, log = train_gan(seed=seed, **make(seed))
            per_step = (time.perf_counter() - start) / 4000
            with torch.no_grad():
                sw = sliced_wasserstein(G(probe), ring, torch.Generator().manual_seed(7))
            modes = [r["modes"] for r in log]
            rows.append([name, seed, modes, log[-1]["quality"], sw, per_step])
    atomic_json(rows, out / f"{stem()}.json")


def stem():
    files = [HERE.with_name(f) for f in ("s01_lines.py", "s03_critic.py", "s05_gp.py",
                                         "s06_sn.py", "s07_r1.py")]
    return "gi08-ring-" + fingerprint(HERE, *files, SEEDS)


def results():
    cache = cached_run(stem(), [sys.executable, str(HERE), "--train", str(cache_dir())],
                       outputs=(".json",))
    return json.loads((cache / f"{stem()}.json").read_text())


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    run_all(Path(sys.argv[2]))
elif __name__ == "__main__":
    print("set-up          seed  modes every 1,000 steps  on a cluster  sliced W2  ms/step")
    for name, seed, modes, quality, sw, per_step in results():
        print(f"{name:15s} {seed:4d}  {' '.join(map(str, modes)):23s} {quality:12.2f}"
              f" {sw:10.3f} {1000 * per_step:12.1f}")
