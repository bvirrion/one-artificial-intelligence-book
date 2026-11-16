"""Sample 64 clips for each test caption and run the whole acceptance test, band by band."""
import torch
from lab.genmetrics import fid_from_features
from s01_spec import BANDS, acceptance, verdict
from s02_data import SEEN, UNSEEN, clips_for
from s04_train import Features, Pixels, generate, load, run


def features(video):
    """The feature network's 32 numbers for every clip (uint8 clips in, 256 at a time)."""
    net = Features()
    net.load_state_dict(run("features")["state"])
    with torch.no_grad():
        return torch.cat([net.eval()(Pixels(video)[i:i + 256])
                          for i in range(0, len(video), 256)])


def real_set(captions, seed, n=64):
    return torch.cat([clips_for(c, n, seed + i) for i, c in enumerate(captions)])


def measure(video, words, real, floor):
    """The five measures of a set of clips; the distance in units of floor."""
    out = acceptance(video, words)
    out["distance"] = fid_from_features(features(real), features(video)) / floor
    return out


def floor_of(captions):
    """The distance between two real sets with these captions, 64 clips each."""
    a, b = (features(real_set(captions, seed)) for seed in (100, 200))
    return fid_from_features(a, b)


if __name__ == "__main__":
    vae, model, scale = load()
    print(f"{'':>9} " + " ".join(f"{k:>9}" for k in BANDS))
    print(f"{'band':>9} " + " ".join(f"{f'{lo:g}-{hi:g}':>9}" for lo, hi in BANDS.values()))
    for name, captions in (("seen", SEEN), ("held out", UNSEEN)):
        words = [c for c in captions for _ in range(64)]
        real, floor = real_set(captions, 100), floor_of(captions)
        rows = {"real": measure(real_set(captions, 300), words, real, floor),
                name: measure(generate(vae, model, scale, words), words, real, floor)}
        for row, values in rows.items():
            passed = sum(verdict(k, v).endswith("pass") for k, v in values.items())
            print(f"{row:>9} " + " ".join(f"{v:9.3f}" for v in values.values()) +
                  f"   {passed} of 5 pass")
        print(f"{'':>9} distance between two real sets: {floor:.4f}")
