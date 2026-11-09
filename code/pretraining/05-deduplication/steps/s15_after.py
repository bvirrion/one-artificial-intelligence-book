import random
import sys

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.chat import load_tokenizer
from lab.corpus import Corpus, load_documents
from lab.dedup import near_duplicates, recitation_rate, stable_hash
from lab.gpt import GPT, GPTConfig

sys.stdout.reconfigure(line_buffering=True)
tok = load_tokenizer()
RECIPE = TrainRecipe(steps=2000, batch_size=16, lr=2e-3, warmup=100)  # D = 2000 x 16 x 64 tokens read
LOW, HIGH = 400, 450  # the length of the planted paragraph, in tokens

train = [p for _, _, text in load_documents("base", "train") for p in text.split("\n\n") if p]
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
target, control = [p for p in held if LOW <= len(tok.encode(p)) <= HIGH][:2]
val = torch.tensor([i for p in held if p not in (target, control) for i in tok.encode(p + "\n\n")])[:65536]


def recitation(model, text):
    """Mean recitation over the paragraph's windows of 40 tokens: 24 given, 16 to recite."""
    ids = tok.encode(text)
    return sum(recitation_rate(model, ids[s:s + 40], prefix=24, n=16) for s in range(0, len(ids) - 39, 40)) / (
        len(range(0, len(ids) - 39, 40)))


def deduplicate(paragraphs):
    """Exact duplicates first, by a stable hash of the normalised text; then near duplicates at 0.8."""
    seen, unique = set(), []
    for p in paragraphs:
        key = stable_hash(" ".join(p.lower().split()).encode("utf8"))
        if key not in seen:
            seen.add(key)
            unique.append(p)
    drop = {i for c in near_duplicates(unique, threshold=0.8) for i in c[1:]}
    print(f"  {len(paragraphs):,} paragraphs: {len(paragraphs) - len(unique):,} exact copies and {len(drop)} near"
          " duplicates removed")
    return [p for i, p in enumerate(unique) if i not in drop]


def run(copies, dedup=False, steps=RECIPE.steps):
    """G3 trained on the books' paragraphs with `copies` copies of the target at random places."""
    paragraphs = train + [target] * copies
    random.Random(0).shuffle(paragraphs)
    if dedup:
        paragraphs = deduplicate(paragraphs)
    data = torch.tensor([i for p in paragraphs for i in tok.encode(p + "\n\n")])
    torch.manual_seed(1)
    model = GPT(GPTConfig(tok.vocab_size, d=64, heads=4, layers=2, block_size=64))
    train_gpt(model, Corpus(tok, data, val), TrainRecipe(steps=steps, batch_size=16, lr=2e-3, warmup=100))
    share = copies * len(tok.encode(target + "\n\n")) / len(data)
    exposures = share * RECIPE.steps * RECIPE.batch_size * 64 / len(tok.encode(target))
    return share, exposures, recitation(model, target), recitation(model, control), full_loss(model, val)


print(f"target {len(tok.encode(target))} tokens; D = {RECIPE.steps * RECIPE.batch_size * 64:,} tokens read")
clean = len([i for p in train for i in tok.encode(p + "\n\n")])
with_copies = clean + 3000 * len(tok.encode(target + "\n\n"))
for name, kwargs in (("3000 copies, deduplicated", {"copies": 3000, "dedup": True}),
                     (f"no copies, {round(RECIPE.steps * clean / with_copies)} steps", {
                         "copies": 0, "steps": round(RECIPE.steps * clean / with_copies)})):
    share, exposures, recited, other, loss = run(**kwargs)
    print(f"{name:<28} recited {recited:.3f}  control {other:.3f}  validation {loss:.3f}")
