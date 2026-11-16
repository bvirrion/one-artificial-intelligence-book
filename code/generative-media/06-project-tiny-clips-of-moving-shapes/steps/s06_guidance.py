"""Guidance weight against caption agreement and the spread of where the objects start."""
from s01_spec import NAMES, acceptance, parse, read
from s02_data import SEEN
from s04_train import generate, load
from s05_sample import real_set


def spread(video, captions, per=64):
    """Mean over captions and their objects of the spread (px) of where the object starts."""
    _, centre = read(video.float() / 255)
    out = []
    for i in range(0, len(captions), per):
        for colour, _, _ in parse(captions[i]):
            start = centre[i:i + per, 0, NAMES.index(colour)]  # (per, 2), nan if not there
            start = start[start.isfinite().all(dim=1)]
            out.append(float(start.std(dim=0).mean()) if len(start) > 1 else 0.0)
    return sum(out) / len(out)


if __name__ == "__main__":
    vae, model, scale = load()
    words = [c for c in SEEN for _ in range(32)]
    print(f"real clips: spread {spread(real_set(SEEN, 300, n=32), words, per=32):.2f} px")
    print("weight  agreement  spread (px)")
    for weight in (1.0, 2.0, 3.0, 5.0, 8.0):
        video = generate(vae, model, scale, words, weight=weight)
        agree = acceptance(video, words)["agreement"]
        print(f"{weight:6.0f}  {agree:9.3f}  {spread(video, words, per=32):11.2f}")
