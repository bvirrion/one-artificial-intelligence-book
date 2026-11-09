import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from release import GPT2_HPARAMS, PUBLISHED, TINYLLAMA, Arch, count, read  # noqa: E402

try:  # the original release's hparams.json: the same model, other spellings
    read(GPT2_HPARAMS, "gpt2")
except KeyError as error:
    print("strict reader, hparams.json:", error)


def lenient(c):
    """The usual quick fix: .get with a plausible default, and unknown keys skipped."""
    heads = c.get("num_attention_heads", 32)
    return Arch("llama", c.get("vocab_size", 32000), c.get("hidden_size", 4096),
                c.get("num_hidden_layers", 32), heads, c.get("num_key_value_heads", heads),
                c.get("intermediate_size", 11008), c.get("max_position_embeddings", 2048),
                "rms", "rotary", "swiglu", c.get("tie_word_embeddings", False), False)


renamed = {("n_kv_heads" if k == "num_key_value_heads" else k): v
           for k, v in TINYLLAMA.items()}
hub = PUBLISHED["tinyllama"]["hub_file"]
for name, config in (("as published", TINYLLAMA), ("key renamed", renamed)):
    a = lenient(config)
    n = count(a)["total"]
    print(f"lenient reader, {name:12s}: kv_heads={a.kv_heads:2d}  {n:,}  "
          f"off by {n - hub:+,}")
try:
    read(renamed)
except KeyError as error:
    print("strict reader, key renamed:", error)
