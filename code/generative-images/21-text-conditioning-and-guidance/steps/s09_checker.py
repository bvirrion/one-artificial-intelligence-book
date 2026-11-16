from lab.scenes import check_caption, find_objects, make_scenes, parse_caption

SWAP = {"left": "right", "right": "left", "above": "below", "below": "above",
        "top": "bottom", "bottom": "top"}


def colour_only(image, caption):
    """A lazy checker: every colour the caption names is somewhere in the image."""
    colours = {o.colour for o in find_objects(image)}
    return all(w["colour"] in colours for w in parse_caption(caption)["objects"])


def wrong_place(caption):
    """The same caption with every position word turned to its opposite."""
    return " ".join(SWAP.get(w, w) for w in caption.split())


if __name__ == "__main__":
    test = make_scenes(300, seed=2)
    pairs = list(zip(test.images, test.captions, strict=True))
    moved = [(im, wrong_place(c)) for im, c in pairs if wrong_place(c) != c]  # not "centre"
    for name, check in (("check_caption", lambda im, c: check_caption(im, c)["all"]),
                        ("colour only", colour_only)):
        right = sum(check(im, c) for im, c in pairs) / len(pairs)
        wrong = sum(check(im, c) for im, c in moved) / len(moved)
        print(f"{name:13}: passes {right:.3f} of true captions,"
              f" {wrong:.3f} of {len(moved)} with the positions reversed")
