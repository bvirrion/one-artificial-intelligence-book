import random

import torch
from lab.base_model import base_model, full_loss
from lab.baseline import backoff_val_loss, fit_backoff
from lab.corpus import load_corpus, load_documents


def paragraphs(split):
    return [p.strip() for _, _, text in load_documents(split=split)
            for p in text.split("\n\n") if len(p.strip()) >= 300]


rng = random.Random(0)
training = paragraphs("train")
picked = rng.sample(paragraphs("val"), 100) + rng.sample(training, 100)
rng.shuffle(picked)
seen = set(training)
clean = [p for p in picked if p not in seen]
print(f"a test slice of {len(picked)} paragraphs; found in the training text: "
      f"{len(picked) - len(clean)}")

corpus = load_corpus()
model, tok = base_model("base")
n, strength = fit_backoff(corpus.train, 528)
print(f"back-off of order {n}, strength {strength}, counted on the training tokens")
print("slice                        tokens    base  back-off")
for name, texts in {"as built": picked, "deduplicated": clean,
                    "the paragraphs seen": [p for p in picked if p in seen]}.items():
    ids = torch.tensor([i for p in texts for i in tok.encode(p + "\n\n")])
    counting = backoff_val_loss(corpus.train, n, 528, strength, val=ids)
    print(f"{name:24s} {len(ids):10,d} {full_loss(model, ids):7.3f} {counting:9.3f}")
