import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from release import GPT2  # noqa: E402  the 22 keys of GPT-2's config.json, as published

ROLES = {
    "shape": ["vocab_size", "n_embd", "n_layer", "n_head", "n_positions", "n_ctx"],
    "training": ["attn_pdrop", "embd_pdrop", "resid_pdrop", "initializer_range"],
    "numerics": ["layer_norm_epsilon", "activation_function"],
    "tokens": ["bos_token_id", "eos_token_id"],
    "library": ["architectures", "model_type", "task_specific_params"],
    "other heads": [k for k in GPT2 if k.startswith("summary_")],
}
print(f"{len(GPT2)} keys")
for role, keys in ROLES.items():
    if role in ("shape", "training", "numerics", "tokens"):
        print(f"{role:12s} " + " ".join(f"{k}={GPT2[k]}" for k in keys))
    elif role == "library":
        print(f"{role:12s} " + " ".join(keys))
    else:
        print(f"{role:12s} summary_{{" + ",".join(k[8:] for k in keys) + "}")
listed = {k for keys in ROLES.values() for k in keys}
print("unclassified:", sorted(set(GPT2) - listed) or "none")
for word in ("intermediate", "inner", "tie", "bias", "norm"):
    found = [k for k in GPT2 if word in k]
    print(f"a key with '{word}' in its name: {found or 'none'}")
