from lab.scenes import caption_of, check_caption
from s02_data import VAL
from s06_guidance import samples


def by_kind(images, scenes, checker=check_caption):
    """Pass rates of each claim for one-object and for two-object captions."""
    out = {}
    for n in (1, 2):
        rows = [checker(im, c) for im, c, o in zip(images, scenes.captions, scenes.objects,
                                                    strict=True) if len(o) == n]
        out[n] = {k: sum(r[k] for r in rows) / len(rows) for k in ("count", "place", "all")}
        out[n]["n"] = len(rows)
    return out


def blind_to_counts(image, caption):
    """A MUTANT checker: the same claims, with the count left out of "all"."""
    r = check_caption(image, caption)
    r["all"] = all(r[k] for k in ("colour", "shape", "size", "place"))
    return r


if __name__ == "__main__":
    images = samples(3.0, 25)
    for name, checker in (("checker", check_caption), ("mutant, no counts", blind_to_counts)):
        for n, r in by_kind(images, VAL, checker).items():
            print(f"{name:17}, {n} object(s) ({r['n']:3}): count {r['count']:.3f},"
                  f" place {r['place']:.3f}, all {r['all']:.3f}")
    two = [i for i, o in enumerate(VAL.objects) if len(o) == 2]
    wrong = [caption_of(VAL.objects[i][:1]) for i in two]  # names only the first object
    for name, checker in (("checker", check_caption), ("mutant, no counts", blind_to_counts)):
        rate = sum(checker(VAL.images[i], c)["all"] for i, c in zip(two, wrong, strict=True))
        print(f"{name:17}, two-object scenes, one-object captions: all {rate / len(two):.3f}")
