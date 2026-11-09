import random
import sys

import torch
from lab.base_model import TrainRecipe, full_loss, train_gpt
from lab.chat import load_tokenizer
from lab.corpus import Corpus, load_documents
from lab.dedup import recitation_rate
from lab.gpt import GPT, GPTConfig

sys.stdout.reconfigure(line_buffering=True)
tok = load_tokenizer()
RECIPE = TrainRecipe(steps=2000, batch_size=16, lr=2e-3, warmup=100)  # D = 2000 x 16 x 64 tokens read
LOW, HIGH = 40, 40  # a short paragraph: one window of 24 tokens given and 16 to recite

train = [p for _, _, text in load_documents("base", "train") for p in text.split("\n\n") if p]
held = [p for _, _, text in load_documents("base", "val") for p in text.split("\n\n") if p]
target, control = [p for p in held if LOW <= len(tok.encode(p)) <= HIGH][:2]
val = torch.tensor([i for p in held if p not in (target, control) for i in tok.encode(p + "\n\n")])[:65536]


def recitation(model, text):
    """Mean recitation over the paragraph's windows of 40 tokens: 24 given, 16 to recite."""
    ids = tok.encode(text)
    return sum(recitation_rate(model, ids[s:s + 40], prefix=24, n=16) for s in range(0, len(ids) - 39, 40)) / (
        len(range(0, len(ids) - 39, 40)))


def run(copies):
    """G3 trained on the books' paragraphs with `copies` copies of the target at random places."""
    paragraphs = train + [target] * copies
    random.Random(0).shuffle(paragraphs)
    data = torch.tensor([i for p in paragraphs for i in tok.encode(p + "\n\n")])
    torch.manual_seed(1)
    model = GPT(GPTConfig(tok.vocab_size, d=64, heads=4, layers=2, block_size=64))
    train_gpt(model, Corpus(tok, data, val), RECIPE)
    share = copies * len(tok.encode(target + "\n\n")) / len(data)
    exposures = share * RECIPE.steps * RECIPE.batch_size * 64 / len(tok.encode(target))
    return share, exposures, recitation(model, target), recitation(model, control), full_loss(model, val)


print(f"target {len(tok.encode(target))} tokens; D = {RECIPE.steps * RECIPE.batch_size * 64:,} tokens read")
print(f"{'copies':>7}{'share':>8}{'exposures':>11}"
      f"{'recited':>9}{'control':>9}{'validation':>12}")
for copies in (1, 30, 300, 900, 2300):
    share, exposures, recited, other, loss = run(copies)
    print(f"{copies:7d}{share:8.2%}{exposures:11.1f}{recited:9.3f}{other:9.3f}{loss:12.3f}")
