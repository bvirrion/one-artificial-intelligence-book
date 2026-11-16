from lab.images import load_fashion
from s03_no_skip import BINS, loss_by_t, tiny

if __name__ == "__main__":
    x0 = load_fashion()[2][:2000] * 2 - 1
    print(("steps:            " + "".join(f"{lo:>4}-{hi:<4}" for lo, hi in BINS)).rstrip())
    for name in ("tiny-skips", "tiny-time-channel"):
        model, saved = tiny(name)
        print(f"{name:17} " + "".join(f"{v:9.4f}" for v in loss_by_t(model, x0)))
