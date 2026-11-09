import time

import torch
from lab.base_model import base_model, base_report, full_loss
from lab.corpus import load_corpus
from lab.kv import SPECIALS, generate_cached
from lab.quant import quantised_copy, size_bytes

model, tok = base_model()
PROMPT = torch.tensor([tok.encode("The cell is the smallest")])  # 8 tokens
NEW = 120  # with the prompt, the model's whole block of 128
MARGIN = 0.01  # a method that changes the weights may cost at most this much validation loss


@torch.no_grad()
def greedy(model, ids, n):
    """The reference: the whole text through the model at every step, no cache, chat ids never chosen."""
    for _ in range(n):
        logits = model(ids)[0, -1]
        logits[list(SPECIALS)] = float("-inf")
        ids = torch.cat([ids, logits.argmax().view(1, 1)], dim=1)
    return ids[0, PROMPT.shape[1]:].tolist()


def ms_per_token(run, n=NEW, repeats=3):
    """Best of three runs: the tokens, and milliseconds per new token."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        tokens = run()
        best = min(best, time.perf_counter() - start)
    return tokens, 1000 * best / n


def row(name, tokens, ms, mb, val):
    """A row passes if it writes the reference's tokens, or, when it changes the weights, stays within MARGIN."""
    same = sum(a == b for a, b in zip(tokens, reference[: len(tokens)], strict=True))
    ok = same == len(tokens) or val - BASE_VAL <= MARGIN
    print(f"{name:24} {ms:7.3f} ms/token {mb:5.2f} MB  val {val:.4f}  same tokens {same:3}/{len(tokens)}  "
          f"{'pass' if ok else 'FAIL'}")


BASE_VAL, MB = base_report()["val"], 4 * sum(p.numel() for p in model.parameters()) / 1e6
reference, ms = ms_per_token(lambda: greedy(model, PROMPT, NEW))
row("PyTorch, no cache", reference, ms, MB, BASE_VAL)
cached, ms = ms_per_token(lambda: generate_cached(model, PROMPT, NEW, temperature=0)[0, 8:].tolist())
row("PyTorch, KV cache", cached, ms, MB, BASE_VAL)
eight = quantised_copy(model, 8, axis=0)  # one scale per row, rounded floats: the loss of 8 bits, not their speed
tokens, ms = ms_per_token(lambda: generate_cached(eight, PROMPT, NEW, temperature=0)[0, 8:].tolist())
row("8-bit weights, per row", tokens, ms, size_bytes(model, 8, axis=0) / 1e6, full_loss(eight, load_corpus().val))
small, _ = base_model("small")  # 64 wide and 2 blocks: what structured pruning to 18 % of the weights would aim at
tokens, ms = ms_per_token(lambda: generate_cached(small, PROMPT, 56, temperature=0)[0, 8:].tolist(), 56)  # block 64
row("SMALL instead of BASE", tokens, ms, 4 * sum(p.numel() for p in small.parameters()) / 1e6,
    base_report("small")["val"])
