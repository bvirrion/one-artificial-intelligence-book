"""Exercise 4: Splitwise's layer-wise transfer in s12's simulator. Layer l's keys and values leave as soon as layer l
is computed, so the link is busy while the prefill runs; what is left after the prefill is the visible transfer. The
split's goodput at 25 and 200 Gb/s, serial against layer-wise, for prompts of 1,024 to 4,096 tokens."""
import heapq
from dataclasses import replace

from _sim import simulator

sim = simulator()
GPU, KV, LAYERS = sim["GPU"], sim["KV_PER_TOKEN"], 32


def visible(prompt, link, layerwise):
    """Seconds between the end of the prefill and the last byte at the decode GPU."""
    move = prompt * KV / link
    if not layerwise:
        return move
    c, x = GPU.prefill(prompt) / LAYERS, move / LAYERS  # per layer: compute, transfer
    return c + LAYERS * x - LAYERS * c if x >= c else x


def split(trace, prefill_gpus, decode_gpus, link, layerwise):
    free, moved = [0.0] * prefill_gpus, []
    for r in sorted(trace, key=lambda r: r.t):
        first = max(r.t, heapq.heappop(free)) + GPU.prefill(r.prompt)
        heapq.heappush(free, first)
        moved.append((r.t, first, replace(r, t=first + visible(r.prompt, link, layerwise))))
    records, decode = [], sim["DecodeOnly"](GPU.t_a, GPU.t_b, GPU.per_ctx)
    for g in range(decode_gpus):
        share = moved[g::decode_gpus]
        done = sim["simulate"]([m[2] for m in share], sim["Continuous"](), decode, sim["SLOTS"],
                               kv_limit=sim["KV_TOKENS"])
        for (arrival, first, _), rec in zip(share, done, strict=True):
            rec.arrival, rec.first, rec.times[0] = arrival, first, first
            records.append(rec)
    return records


print("prompt  link       visible serial  layer-wise (ms)   goodput serial  layer-wise  co-located")
for prompt in (1024, 2048, 4096):
    co = sim["goodput"](lambda t: sim["colocated"](t, 4), prompt)
    for gbps in (25, 200):
        link = gbps * 1e9 / 8
        best = [max(sim["goodput"](lambda t, p=p, w=w, k=link: split(t, p, 4 - p, k, w), prompt)
                    for p in (1, 2, 3)) for w in (False, True)]
        print(f"{prompt:6}  {gbps:3} Gb/s {1000 * visible(prompt, link, False):14.1f}"
              f" {1000 * visible(prompt, link, True):11.1f} {best[0]:17.1f} {best[1]:11.1f} {co:11.1f}")
