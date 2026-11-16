"""Three wordings of the same class prompts for shape: how far zero-shot accuracy moves with
the words around the class name, on seen and held-out combinations."""
from common import SEEN, UNSEEN, zero_shot
from lab import clip_small

TEMPLATES = ("a {}", "a large {}", "a small {} at the centre")

if __name__ == "__main__":
    model = clip_small.clip_model("learned")[0]
    print("prompt for shape             seen    held out")
    for t in TEMPLATES:
        seen, held = (zero_shot(model, d, "shape", t) for d in (SEEN, UNSEEN))
        print(f"{t!r:<27}  {seen:5.1f}%   {held:5.1f}%")
