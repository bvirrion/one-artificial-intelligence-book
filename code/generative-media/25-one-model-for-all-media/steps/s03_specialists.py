"""Two specialists, the same recipe on one medium each: 400 steps of 32 on chapter 22's image
questions, or on chapter 23's spoken sentences as semantic units."""
from shared import accuracy, image_test, load, show, speech_test

if __name__ == "__main__":
    for name, test in (("image", image_test), ("audio", speech_test)):
        model, tok, run = load(name)
        print(f"{name} specialist, {run['seconds'] / 60:.1f} min")
        show("", accuracy(model, tok, test(tok)))
