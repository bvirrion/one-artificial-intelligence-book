"""The shared model again with adapters of rank 32 instead of 8: four times the trainable
weights in the backbone, the same 800 steps."""
from shared import accuracy, image_test, load, show, speech_test

if __name__ == "__main__":
    model, tok, run = load("shared-50", rank=32)
    print(f"shared, rank 32, {run['seconds'] / 60:.1f} min")
    for label, test in (("images", image_test), ("speech", speech_test)):
        show(label, accuracy(model, tok, test(tok)))
