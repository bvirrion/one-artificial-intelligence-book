import time

import torch
from lab.base_model import base_model

model, tok = base_model()
SPECIALS = slice(512, None)  # the 16 chat ids: the base model never saw them, so it may not write them


@torch.no_grad()
def stream(model, ids, n):
    """Yield n greedy tokens one at a time. No cache yet: each token re-reads the whole context."""
    for _ in range(n):
        logits = model(ids)[0, -1]
        logits[SPECIALS] = float("-inf")
        next_id = logits.argmax().view(1, 1)
        ids = torch.cat([ids, next_id], dim=1)
        yield next_id.item()


def time_to_first_token(start, stamps):
    return stamps[0] - start


def inter_token_latencies(stamps):
    return [b - a for a, b in zip(stamps, stamps[1:], strict=False)]


def end_to_end(start, stamps):
    return stamps[-1] - start


def output_throughput(start, stamps):
    """Output tokens per second of the whole request. The prompt is not output."""
    return len(stamps) / end_to_end(start, stamps)


for copies in (1, 5):
    prompt = torch.tensor([tok.encode(" ".join(["The old house stood at the end of the lane."] * copies))])
    start = time.perf_counter()
    stamps = [time.perf_counter() for _ in stream(model, prompt, 24)]
    itl = inter_token_latencies(stamps)
    wrong = (prompt.shape[1] + len(stamps)) / end_to_end(start, stamps)
    print(f"prompt {prompt.shape[1]:3d} tokens: TTFT {1000 * time_to_first_token(start, stamps):.1f} ms, "
          f"mean ITL {1000 * sum(itl) / len(itl):.1f} ms, end to end {1000 * end_to_end(start, stamps):.0f} ms")
    print(f"    output throughput {output_throughput(start, stamps):.0f} tokens/s; "
          f"counting the prompt too, {wrong:.0f} tokens/s")
