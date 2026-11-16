"""Exercises 5 and 6: is the first object of a caption drawn as asked more often than the
second, and does swapping the two halves of a caption change what is drawn?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_spec import NAMES, acceptance, direction, parse, read  # noqa: E402
from s02_data import SEEN  # noqa: E402
from s04_train import generate, load  # noqa: E402


def by_place(video, captions):
    """The share of first objects and of second objects drawn moving as asked."""
    _, centre = read(video.float() / 255)
    right = [[], []]
    for b, caption in enumerate(captions):
        for place, (colour, _, head) in enumerate(parse(caption)):
            right[place].append(direction(centre[b, :, NAMES.index(colour)]) == head)
    return [sum(r) / len(r) for r in right]


vae, model, scale = load()
words = [c for c in SEEN for _ in range(64)]
swapped = [", ".join(reversed(c.split(", "))) for c in words]
for name, captions in (("as written", words), ("swapped", swapped)):
    video = generate(vae, model, scale, captions)
    first, second = by_place(video, captions)
    print(f"{name:>10}: agreement {acceptance(video, captions)['agreement']:.3f}; "
          f"first object {first:.3f}, second {second:.3f}")
