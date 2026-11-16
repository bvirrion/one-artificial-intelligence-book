import random

from lab.scenes import check_caption, grade, make_scenes

if __name__ == "__main__":
    test = make_scenes(500, seed=2)
    for caption in test.captions[:4]:
        print(caption)
    verdict = check_caption(test.images[0], test.captions[0])
    print({k: v for k, v in verdict.items() if k != "found"})
    shuffled = test.captions[1:] + test.captions[:1]  # every image with another's caption
    random.Random(0).shuffle(shuffled)
    for name, captions in (("own captions", test.captions), ("other captions", shuffled)):
        scores = grade(test.images, captions)
        print(f"{name:14}: " + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
