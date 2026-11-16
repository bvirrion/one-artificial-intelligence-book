"""Ch. 28's language-model tools: sentences of the One Course corpus, from training chapters
and from held-out ones, and two readers of them.

    sentences(split, n=300, seed=0) -> n sentences of 80 to 160 characters, no formulas
    bits_per_char(model, tok, sentence) -> the base model's loss on its second half
    Lookup(text).complete(prompt, n) -> what followed the prompt's last 30 characters
        in `text`, or "" if they never occur: a reader that has learned nothing but the text
"""
import re

import numpy as np
import torch
import torch.nn.functional as F
from lab.corpus import load_documents


def sentences(split, n=300, seed=0):
    found = [s for _, _, text in load_documents("base", split=split)
             for s in re.split(r"(?<=[.])\s+", text)
             if 80 < len(s) < 160 and "\\" not in s and "$" not in s]
    return [found[i] for i in np.random.default_rng(seed).permutation(len(found))[:n]]


def bits_per_char(model, tok, sentence):
    head = tok.encode(sentence[:len(sentence) // 2])
    tail = tok.encode(sentence)[len(head):]
    with torch.no_grad():
        logits = model(torch.tensor([head + tail]))[0, len(head) - 1:-1]
    nats = F.cross_entropy(logits, torch.tensor(tail), reduction="sum").item()
    return nats / np.log(2) / (len(sentence) - len(sentence) // 2)


class Lookup:
    def __init__(self, text):
        self.text = text

    def complete(self, prompt, n):
        at = self.text.find(prompt[-30:])
        return "" if at < 0 else self.text[at + 30:at + 30 + n]
