"""Zero-shot classification: the shape and the colour of one-object scenes, named by the
nearest class prompt, no label in training; seen and held-out combinations, and chance."""
from common import SEEN, UNSEEN, zero_shot
from lab import clip_small

if __name__ == "__main__":
    model = clip_small.clip_model("learned")[0]
    print("prompt 'a {}'     shape    colour")
    for label, data in (("seen", SEEN), ("held out", UNSEEN)):
        s, c = (zero_shot(model, data, k, "a {}") for k in ("shape", "colour"))
        print(f"{label:<15}  {s:5.1f}%   {c:5.1f}%")
    print(f"chance           {100 / 4:5.1f}%   {100 / 6:5.1f}%")
