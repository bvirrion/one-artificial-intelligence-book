"""What a spoken turn costs the assistant: its forward pass, batch 32, on the positions each
route needs for a sentence of the average length, against the cascade's text question.
Timed on a shared laptop, one thread."""
import time

import numpy as np
import torch
from alm import TEST, inputs, prompt
from lab.assistant import assistant
from lab.chat import load_tokenizer


@torch.no_grad()
def ms(gpt, length, repeats=20):
    ids = torch.randint(512, (32, length))
    gpt(ids)
    start = time.perf_counter()
    for _ in range(repeats):
        gpt(ids)
    return 1000 * (time.perf_counter() - start) / repeats


if __name__ == "__main__":
    torch.set_num_threads(1)
    gpt, tok = assistant("base")[0], load_tokenizer()
    utts = TEST[:100]
    question = len(prompt(tok, 0, "how many words?")[0])
    text = np.mean([len(tok.encode(u.text)) for u in utts])
    routes = {"cascade: transcript as text": text}
    routes |= {kind: np.mean([len(a) for a in inputs(kind, utts)]) for kind in
               ("units", "features", "codec")}
    for name, n in routes.items():
        length = int(round(n)) + question
        print(f"{name:<28} {length:4d} positions  {ms(gpt, length):6.1f} ms")
