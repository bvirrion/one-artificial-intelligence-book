from lab.gpt import GPTConfig


def count(cfg):
    """Trainable values of the lab's GPT, by component, from its shapes."""
    d, ff, N = cfg.d, cfg.ff_mult * cfg.d, cfg.layers
    return {"token": cfg.vocab_size * d, "position": cfg.block_size * d, "attention": N * 4 * d * d,
            "feed_forward": N * (d * ff + ff + ff * d + d), "norms": (2 * N + 1) * 2 * d, "head": d * cfg.vocab_size}


print("    d   parameters  token+head  attention  feed-forward  other")
for d in (32, 64, 128, 256, 512, 1024):
    parts = count(GPTConfig(528, d, d // 32, 4, 128))
    total = sum(parts.values())
    ends = (parts["token"] + parts["head"]) / total
    other = (parts["position"] + parts["norms"]) / total
    print(f"{d:5d} {total:12,} {ends:11.1%} {parts['attention'] / total:10.1%} "
          f"{parts['feed_forward'] / total:13.1%} {other:6.1%}")
