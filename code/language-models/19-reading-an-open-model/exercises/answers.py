"""The exercises' numbers, from the configs and the formula in release.py. Run: python answers.py."""
import dataclasses
import math

from release import GPT2, OLMOE, TINYLLAMA, Arch, active, count, read

# GPT-2 paper, Table 2: layers and width of the four sizes; the paper's printed counts (ledger F2).
SIZES = {"small": (12, 768, 117), "medium": (24, 1024, 345), "large": (36, 1280, 762), "xl": (48, 1600, 1542)}
# config.json of openai-community/openai-gpt (ledger F10): vocabulary and context of the first GPT.
GPT1 = {"vocab_size": 40478, "n_positions": 512, "n_embd": 768, "n_layer": 12, "n_head": 12}
GPT1_HUB = 119_680_512


def gpt2_size(layers, d, vocab=50257):
    a = dataclasses.replace(read(GPT2), layers=layers, d=d, heads=d // 64, kv_heads=d // 64, ff=4 * d,
                            vocab=vocab)
    return count(a)["total"]


def gpt1_count():
    """Post-norm: two LayerNorms per block and none at the end; head tied; learned positions."""
    c = GPT1
    a = Arch("gpt1", c["vocab_size"], c["n_embd"], c["n_layer"], c["n_head"], c["n_head"], 4 * c["n_embd"],
             c["n_positions"], "layer", "learned", "gelu", True, True)
    return count(a)["total"] - 2 * c["n_embd"]  # no final norm


def vocab_interval():
    """Vocabulary sizes V for which all four GPT-2 sizes round to the paper's millions."""
    lo, hi = -math.inf, math.inf
    for layers, d, printed in SIZES.values():
        rest = gpt2_size(layers, d, vocab=0)
        lo = max(lo, math.ceil((printed * 1e6 - 0.5e6 - rest) / d))
        hi = min(hi, math.floor((printed * 1e6 + 0.5e6 - rest) / d))
    return lo, hi


def kv_cache_bytes(a: Arch, tokens, bytes_per=2):
    return 2 * a.layers * a.kv_heads * a.head_d * bytes_per * tokens


def params_json_reader(p):
    """The reference code's spellings (dim, n_layers, n_heads, n_kv_heads, multiple_of): ff is computed."""
    hidden = int(2 * 4 * p["dim"] / 3)
    if p.get("ffn_dim_multiplier") is not None:
        hidden = int(p["ffn_dim_multiplier"] * hidden)
    ff = p["multiple_of"] * ((hidden + p["multiple_of"] - 1) // p["multiple_of"])
    return Arch("llama", p["vocab_size"], p["dim"], p["n_layers"], p["n_heads"], p["n_kv_heads"], ff,
                2048, "rms", "rotary", "swiglu", False, False)


# TinyLlama's shape written in the reference code's spellings: a file of ours, not one the release publishes.
PARAMS_JSON = {"dim": 2048, "n_layers": 22, "n_heads": 32, "n_kv_heads": 4, "vocab_size": 32000,
               "multiple_of": 256, "ffn_dim_multiplier": None, "norm_eps": 1e-5}


def main():
    g2, tl, ol = read(GPT2), read(TINYLLAMA), read(OLMOE)
    print("ex1  bytes:", count(g2)["total"] * 4, 137_022_720 * 4, count(tl)["total"] * 4, count(ol)["total"] * 2)
    g1 = gpt1_count()
    print("ex2  GPT-1:", g1, GPT1_HUB - g1, 12 * 512 * 512)
    print("ex3  index tensors:", ol.layers * (9 + 3 * ol.experts) + 3)
    mha = dataclasses.replace(tl, kv_heads=tl.heads)
    print("ex4  kv:", count(mha)["total"], kv_cache_bytes(tl, 1), kv_cache_bytes(mha, 1),
          kv_cache_bytes(tl, 2048), kv_cache_bytes(mha, 2048))
    c = count(ol)
    print("ex5  OLMoE active:", active(ol), active(ol) / c["total"], c["feed_forward"] / c["total"],
          2 * active(ol))
    for name, n, tokens in (("tinyllama", count(tl)["total"], 3e12), ("olmoe active", active(ol), 5.1e12),
                            ("olmoe total", c["total"], 5.1e12)):
        print(f"ex6  {name}: 6ND {6 * n * tokens:.3e}  tokens per parameter {tokens / n:.0f}")
    print("ex7  interval:", vocab_interval(), {k: gpt2_size(n, d, 40478) for k, (n, d, _) in SIZES.items()},
          "one layer fewer:", gpt2_size(11, 768), gpt2_size(23, 1024))
    p = params_json_reader(PARAMS_JSON)
    print("ex8  params.json:", p.ff, count(p)["total"])


if __name__ == "__main__":
    main()
