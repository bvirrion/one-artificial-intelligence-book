"""Exercise: the shared model asked an image question with a spoken sentence at its slots, and a
spoken question with an image: what kind of answer does each slot kind call for?"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from shared import AUDIO, IMAGE, answer, chapter_23, image_test, load, row  # noqa: E402

if __name__ == "__main__":
    model, tok, _ = load("shared-50")
    alm = chapter_23()
    units = alm.inputs("units", alm.TEST[:100])
    images = [r for k, r, _ in image_test(tok) if k == "colour"][:100]
    said = [answer(model, tok, row(tok, AUDIO, len(u), "what colour is the disc?", None, "audio", u))
            for u in units]
    print("image question, speech in the slots:", Counter(said).most_common(4))
    said = [answer(model, tok, row(tok, IMAGE, 16, "how many words?", None, "image", r[3]))
            for r in images]
    print("spoken question, an image in the slots:", Counter(said).most_common(4))
