"""One backbone for both: 800 steps, each batch's rows drawn half from the image questions and
half from the spoken ones, so that each medium gets as many rows as its specialist did."""
from shared import accuracy, image_test, load, show, speech_test

if __name__ == "__main__":
    model, tok, run = load("shared-50")
    print(f"shared, {run['seconds'] / 60:.1f} min")
    for label, test in (("images", image_test), ("speech", speech_test)):
        show(label, accuracy(model, tok, test(tok)))
