"""Held-out pairs: is a green shape ever drawn moving up, having never been seen to?"""
from collections import Counter

from s01_spec import NAMES, direction, parse, read
from s02_data import HELD_OUT, SEEN, UNSEEN
from s04_train import generate, load


def objects(video, captions):
    """(colour, asked, drawn, seen in training?) for every object of every caption."""
    _, centre = read(video.float() / 255)
    out = []
    for b, caption in enumerate(captions):
        for colour, _, head in parse(caption):
            drawn = direction(centre[b, :, NAMES.index(colour)])
            out.append((colour, head, drawn, (colour, head) not in HELD_OUT))
    return out


if __name__ == "__main__":
    vae, model, scale = load()
    rows = []
    for name, captions in (("seen", SEEN), ("held-out", UNSEEN)):
        words = [c for c in captions for _ in range(64)]
        rows += [(name, *r) for r in objects(generate(vae, model, scale, words), words)]
    groups = {"seen captions": lambda r: r[0] == "seen",
              "held-out captions, seen pair": lambda r: r[0] != "seen" and r[4],
              "held-out captions, held-out pair": lambda r: not r[4]}
    for group, test in groups.items():
        mine = [r for r in rows if test(r)]
        right = sum(r[2] == r[3] for r in mine) / len(mine)
        print(f"{group:>32}: {len(mine)} objects, {right:.3f} drawn moving as asked")
    for colour, head in sorted(HELD_OUT):
        drawn = Counter(r[3] or "missing" for r in rows if r[1:3] == (colour, head))
        total = sum(drawn.values())
        print(f"{colour} asked {head}: " + ", ".join(f"{d} {n / total:.0%}"
                                                    for d, n in drawn.most_common()))
