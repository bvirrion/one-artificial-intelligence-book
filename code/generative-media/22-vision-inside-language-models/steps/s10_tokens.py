"""What image tokens cost: the assistant's forward pass, batch 32, on a question alone, with
16 image tokens (pooled 2 x 2), and with all 64 patch tokens. Timed on a shared laptop."""
import time

import torch
from lab.assistant import assistant
from lab.chat import load_tokenizer
from lab.vlm import vlm_prompt


@torch.no_grad()
def ms_per_pass(gpt, length, repeats=20):
    ids = torch.randint(512, (32, length))
    gpt(ids)  # warm up
    start = time.perf_counter()
    for _ in range(repeats):
        gpt(ids)
    return 1000 * (time.perf_counter() - start) / repeats


if __name__ == "__main__":
    torch.set_num_threads(1)
    gpt, _ = assistant("base")
    question = len(vlm_prompt(load_tokenizer(), "what colour is the disc?", slots=False)[0])
    base = None
    for label, image in (("question alone", 0), ("16 image tokens", 16),
                         ("64 patch tokens", 64)):
        length = question + image
        ms = ms_per_pass(gpt, length)
        base = base or ms
        print(f"{label:<16} {length:3d} tokens  {ms:6.1f} ms  x{ms / base:.1f}")
