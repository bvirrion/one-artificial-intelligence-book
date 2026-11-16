"""A test that would have caught the bug before any accuracy was measured: give each question
another scene's image, and count the answers that change. A model that looks must change
many of its answers about colour, shape and place; one that does not changes none."""
from common import FEATURES, QAS
from tiny import answer, load


def image_sensitivity(model, tok, n=200, kinds=("colour", "shape", "where")):
    """Share, in %, of answers that change when the image is another scene's."""
    qs = [(i, q) for i, t in enumerate(QAS[:n]) for k, q, _ in t if k in kinds]
    own = answer(model, tok, FEATURES[[i for i, _ in qs]], [q for _, q in qs])
    other = answer(model, tok, FEATURES[[(i + 1) % n for i, _ in qs]], [q for _, q in qs])
    return 100 * sum(a != b for a, b in zip(own, other, strict=True)) / len(qs), len(qs)


def test_image_sensitivity(model, tok, least=30.0):
    changed, n = image_sensitivity(model, tok)
    verdict = "pass" if changed >= least else "FAIL"
    return f"{changed:5.1f}% of {n} answers change with another image: {verdict}"


if __name__ == "__main__":
    for name in ("stage2", "bug"):
        model, tok, _ = load(name)
        print(f"{name:<7}", test_image_sensitivity(model, tok))
