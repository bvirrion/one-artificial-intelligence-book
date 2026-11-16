"""A rediscovery test: give a reader the first half of a sentence and ask for what follows.
Sentences from training chapters against held-out ones; the base model's loss, then a
lookup in the training text, which reproduces exactly what it has read."""
import numpy as np
import reread
from lab.base_model import base_model
from lab.corpus import load_documents

model, tok = base_model("base")
model.eval()
lookup = reread.Lookup("\n".join(t for _, _, t in load_documents("base", split="train")))
for split in ("train", "val"):
    sents = reread.sentences(split)
    bits = np.mean([reread.bits_per_char(model, tok, s) for s in sents])
    pairs = [(s[:len(s) // 2], s[len(s) // 2:][:25]) for s in sents]
    exact = np.mean([lookup.complete(head, 25) == tail for head, tail in pairs])
    print(f"{split:5s}: base model {bits:.3f} bits per character on the second half; "
          f"lookup completes {exact:.0%}")
