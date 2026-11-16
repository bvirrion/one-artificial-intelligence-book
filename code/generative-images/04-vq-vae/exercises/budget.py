"""Weekend problem: a codebook budget, across codebook sizes, without and with dead-code resets."""
import math
import sys
from pathlib import Path

import _path  # noqa: F401
import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from s05_train import VQVAE, fashion, train
from s06_collapse import usage
from s09_reset import reset_dead

HERE = Path(__file__).resolve()
STEPS = HERE.parents[1] / "steps"
SIZES = (16, 64, 256, 512, 1024)


def stem(codes, fix):
    return f"gi04-budget-{codes}-{fix}-" + fingerprint(HERE, STEPS / "s05_train.py",
                                                     STEPS / "s09_reset.py")


def model_for(codes, fix):
    s = stem(codes, fix)
    cache = cached_run(s, [sys.executable, str(HERE), "--train", str(codes), fix, str(cache_dir())])
    model = VQVAE(codes=codes)
    model.load_state_dict(torch.load(cache / f"{s}.pt"))
    return model.eval()


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    codes, fix, out = int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    every = reset_dead() if fix == "reset" else None
    model, log = train(VQVAE(codes=codes), fashion()[0], every=every)
    atomic_save(model.state_dict(), out / f"{stem(codes, fix)}.pt")
    atomic_json(log, out / f"{stem(codes, fix)}.json")
elif __name__ == "__main__":
    x = fashion()[1]
    print(" codes  fix     test error  used  perplexity  bits per image (49 log2 perplexity)")
    for fix in ("plain", "reset"):
        for codes in SIZES:
            error, used, perplexity = usage(model_for(codes, fix), x)
            print(f"{codes:6d}  {fix:6s}  {error:10.4f}  {used:4d}  {perplexity:10.1f}"
                  f"  {49 * math.log2(perplexity):8.0f}")
