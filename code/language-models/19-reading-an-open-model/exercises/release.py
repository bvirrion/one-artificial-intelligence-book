"""Three open releases, read: their configs as published, a strict reader, a count by component, and a build.

The configs are transcribed from the files each release publishes (ledger F1, F4, F7; every value as printed there,
keys in their own spelling). No weights are downloaded or stored: the builds below are our own modules, made on the
`meta` device, which records shapes and allocates nothing.
"""
from dataclasses import asdict, dataclass

import torch
from lab.modern import RMSNorm, SwiGLU
from torch import nn

# config.json of openai-community/gpt2 on the Hugging Face Hub (ledger F1), every key.
GPT2 = {
    "activation_function": "gelu_new", "architectures": ["GPT2LMHeadModel"], "attn_pdrop": 0.1,
    "bos_token_id": 50256, "embd_pdrop": 0.1, "eos_token_id": 50256, "initializer_range": 0.02,
    "layer_norm_epsilon": 1e-05, "model_type": "gpt2", "n_ctx": 1024, "n_embd": 768, "n_head": 12,
    "n_layer": 12, "n_positions": 1024, "resid_pdrop": 0.1, "summary_activation": None,
    "summary_first_dropout": 0.1, "summary_proj_to_labels": True, "summary_type": "cls_index",
    "summary_use_proj": True, "task_specific_params": {"text-generation": {"do_sample": True, "max_length": 50}},
    "vocab_size": 50257,
}
# hparams.json of the original 124M release (ledger F2): the same model, other spellings.
GPT2_HPARAMS = {"n_vocab": 50257, "n_ctx": 1024, "n_embd": 768, "n_head": 12, "n_layer": 12}
# config.json of TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T (ledger F4), every key.
TINYLLAMA = {
    "architectures": ["LlamaForCausalLM"], "bos_token_id": 1, "eos_token_id": 2, "hidden_act": "silu",
    "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 5632, "max_position_embeddings": 2048,
    "model_type": "llama", "num_attention_heads": 32, "num_hidden_layers": 22, "num_key_value_heads": 4,
    "pretraining_tp": 1, "rms_norm_eps": 1e-05, "rope_scaling": None, "tie_word_embeddings": False,
    "torch_dtype": "float32", "transformers_version": "4.31.0.dev0", "use_cache": True, "vocab_size": 32000,
}
# config.json of allenai/OLMoE-1B-7B-0924 (ledger F7), every key.
OLMOE = {
    "architectures": ["OlmoeForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "clip_qkv": None,
    "eos_token_id": 50279, "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02,
    "intermediate_size": 1024, "max_position_embeddings": 4096, "model_type": "olmoe", "norm_topk_prob": False,
    "num_attention_heads": 16, "num_experts": 64, "num_experts_per_tok": 8, "num_hidden_layers": 16,
    "num_key_value_heads": 16, "output_router_logits": False, "pad_token_id": 1, "rope_scaling": None,
    "rope_theta": 10000.0, "router_aux_loss_coef": 0.01, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    "transformers_version": "4.43.0.dev0", "use_cache": True, "vocab_size": 50304,
}
CONFIGS = {"gpt2": GPT2, "tinyllama": TINYLLAMA, "olmoe": OLMOE}

# What each release states about its size (ledger F1-F3, F5-F6, F8-F9).
PUBLISHED = {
    "gpt2": {"paper": "117M", "readme": "124M", "hub_file": 137_022_720},
    "tinyllama": {"paper": "1.1B", "hub_file": 1_100_048_384},
    "olmoe": {"paper": "6.9B total, 1.3B active", "hub_file": 6_919_161_856, "index_bytes": 13_838_323_712},
}
# The OLMoE weight index (ledger F8): how many tensors of each name pattern it lists, N standing for a number.
OLMOE_INDEX = {
    "lm_head.weight": 1, "model.embed_tokens.weight": 1, "model.norm.weight": 1,
    "model.layers.N.input_layernorm.weight": 16, "model.layers.N.post_attention_layernorm.weight": 16,
    "model.layers.N.self_attn.q_proj.weight": 16, "model.layers.N.self_attn.k_proj.weight": 16,
    "model.layers.N.self_attn.v_proj.weight": 16, "model.layers.N.self_attn.o_proj.weight": 16,
    "model.layers.N.self_attn.q_norm.weight": 16, "model.layers.N.self_attn.k_norm.weight": 16,
    "model.layers.N.mlp.gate.weight": 16, "model.layers.N.mlp.experts.N.gate_proj.weight": 1024,
    "model.layers.N.mlp.experts.N.up_proj.weight": 1024, "model.layers.N.mlp.experts.N.down_proj.weight": 1024,
}


@dataclass(frozen=True)
class Arch:
    """Every decision a count or a build needs, and nothing the config holds for training or generation."""
    family: str
    vocab: int
    d: int
    layers: int
    heads: int
    kv_heads: int
    ff: int
    context: int
    norm: str  # "layer" or "rms"
    position: str  # "learned" or "rotary"
    activation: str  # "gelu" or "swiglu"
    tied: bool
    bias: bool
    experts: int = 0
    top_k: int = 0
    qk_norm: bool = False

    @property
    def head_d(self):
        return self.d // self.heads


# Keys a reader may use, keys it knowingly ignores, and decisions the family's code fixes without a key.
SHAPE = {
    "gpt2": {"vocab": "vocab_size", "d": "n_embd", "layers": "n_layer", "heads": "n_head", "context": "n_positions"},
    "llama": {"vocab": "vocab_size", "d": "hidden_size", "layers": "num_hidden_layers",
              "heads": "num_attention_heads", "kv_heads": "num_key_value_heads", "ff": "intermediate_size",
              "context": "max_position_embeddings"},
}
SHAPE["olmoe"] = {**SHAPE["llama"], "experts": "num_experts", "top_k": "num_experts_per_tok"}
IGNORED = {
    "gpt2": {"activation_function", "architectures", "attn_pdrop", "bos_token_id", "embd_pdrop", "eos_token_id",
             "initializer_range", "layer_norm_epsilon", "model_type", "n_ctx", "resid_pdrop", "summary_activation",
             "summary_first_dropout", "summary_proj_to_labels", "summary_type", "summary_use_proj",
             "task_specific_params"},
    "llama": {"architectures", "bos_token_id", "eos_token_id", "hidden_act", "initializer_range", "model_type",
              "pretraining_tp", "rms_norm_eps", "rope_scaling", "torch_dtype", "transformers_version", "use_cache"},
}
IGNORED["olmoe"] = IGNORED["llama"] | {"attention_bias", "attention_dropout", "clip_qkv", "norm_topk_prob",
                                       "output_router_logits", "pad_token_id", "rope_theta",
                                       "router_aux_loss_coef"}


CHOICES = {"gpt2": {}, "llama": {"tied": "tie_word_embeddings"},
           "olmoe": {"tied": "tie_word_embeddings"}}
FIXED = {  # set by the family's modelling code, not by its config (ledger F3, F6, F9)
    "gpt2": dict(norm="layer", position="learned", activation="gelu", tied=True, bias=True),
    "llama": dict(norm="rms", position="rotary", activation="swiglu", bias=False),
    "olmoe": dict(norm="rms", position="rotary", activation="swiglu", bias=False,
                  qk_norm=True),
}


def read(config, family=None):
    """Strict: each field from a key or from the family's code; unknown keys are errors."""
    family = family or config["model_type"]
    used = SHAPE[family] | CHOICES[family]
    unknown = set(config) - set(used.values()) - IGNORED[family]
    if unknown:
        raise KeyError(f"{family}: keys this reader does not know: {sorted(unknown)}")
    fields = {name: config[key] for name, key in used.items()}  # missing: KeyError
    fields.setdefault("kv_heads", fields["heads"])  # GPT-2 has no key for these two:
    fields.setdefault("ff", 4 * fields["d"])  # its code uses h key-value heads and 4d
    return Arch(family, **fields, **FIXED[family])


def show(a: Arch, width=88) -> str:
    """The decisions as key=value, wrapped to the width."""
    lines, line = [], ""
    for key, value in asdict(a).items():
        item = f"{key}={value}"
        if line and len(line) + 1 + len(item) > width:
            lines.append(line)
            line = ""
        line = f"{line} {item}".strip()
    return "\n".join(lines + [line])


def count(a: Arch) -> dict:
    """Parameters by component, from the decisions alone."""
    norm = 2 * a.d if a.norm == "layer" else a.d  # LayerNorm: gain and shift; RMSNorm: gain
    kv = a.kv_heads * a.head_d
    attention = 2 * a.d * a.d + 2 * a.d * kv + (2 * a.d + 2 * kv if a.bias else 0)
    if a.activation == "gelu":
        one_ff = 2 * a.d * a.ff + (a.ff + a.d if a.bias else 0)
    else:
        one_ff = 3 * a.d * a.ff
    counts = {
        "token": a.vocab * a.d,
        "position": a.context * a.d if a.position == "learned" else 0,
        "attention": a.layers * attention,
        "qk_norms": a.layers * (a.d + kv) if a.qk_norm else 0,
        "feed_forward": a.layers * one_ff * max(a.experts, 1),
        "router": a.layers * a.d * a.experts,
        "norms": (2 * a.layers + 1) * norm,
        "head": 0 if a.tied else a.vocab * a.d,
    }
    return {**counts, "total": sum(counts.values())}


def active(a: Arch) -> int:
    """Parameters one token uses: the top-k experts of each layer instead of all of them."""
    c = count(a)
    if not a.experts:
        return c["total"]
    return c["total"] - c["feed_forward"] + c["feed_forward"] // a.experts * a.top_k


def rotate(x, base=10000.0):
    """Rotary position embedding on (B, h, T, d_h): pairs (i, i + d_h/2) turn by position times a frequency."""
    T, half = x.shape[-2], x.shape[-1] // 2
    freq = base ** (-torch.arange(half, device=x.device) / half)
    angle = torch.arange(T, device=x.device)[:, None] * freq[None, :]
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


def make_norm(a: Arch, width):
    return nn.LayerNorm(width) if a.norm == "layer" else RMSNorm(width)


class Attention(nn.Module):
    def __init__(self, a: Arch, keep_mask=False):
        super().__init__()
        self.a, kv = a, a.kv_heads * a.head_d
        self.query, self.out = nn.Linear(a.d, a.d, bias=a.bias), nn.Linear(a.d, a.d, bias=a.bias)
        self.key, self.value = nn.Linear(a.d, kv, bias=a.bias), nn.Linear(a.d, kv, bias=a.bias)
        if a.qk_norm:
            self.q_norm, self.k_norm = make_norm(a, a.d), make_norm(a, kv)
        mask = torch.ones(a.context, a.context, dtype=torch.bool).tril().view(1, 1, a.context, a.context)
        self.register_buffer("mask", mask, persistent=keep_mask)  # True: what the old GPT-2 files kept

    def forward(self, x):
        a, (B, T, _) = self.a, x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)
        if a.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q = q.view(B, T, a.heads, a.head_d).transpose(1, 2)
        k, v = (t.view(B, T, a.kv_heads, a.head_d).transpose(1, 2) for t in (k, v))
        if a.position == "rotary":
            q, k = rotate(q), rotate(k)
        k = k.repeat_interleave(a.heads // a.kv_heads, dim=1)
        v = v.repeat_interleave(a.heads // a.kv_heads, dim=1)
        scores = (q @ k.transpose(-2, -1) / a.head_d**0.5).masked_fill(~self.mask[..., :T, :T], float("-inf"))
        return self.out((scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, a.d))


class Experts(nn.Module):
    """A router and E SwiGLU experts; each token's output is its top-k experts weighted by their probabilities."""

    def __init__(self, a: Arch, normalise=False):
        super().__init__()
        self.a, self.normalise = a, normalise
        self.router = nn.Linear(a.d, a.experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(a.d, a.ff) for _ in range(a.experts))

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        weight, chosen = self.router(flat).softmax(-1).topk(self.a.top_k, dim=-1)
        if self.normalise:
            weight = weight / weight.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = (chosen == e).nonzero(as_tuple=True)
            out.index_add_(0, token, expert(flat[token]) * weight[token, slot, None])
        return out.view_as(x)


def feed_forward(a: Arch):
    if a.experts:
        return Experts(a)
    if a.activation == "swiglu":
        return SwiGLU(a.d, a.ff)
    return nn.Sequential(nn.Linear(a.d, a.ff, bias=a.bias), nn.GELU(approximate="tanh"),
                         nn.Linear(a.ff, a.d, bias=a.bias))


class Block(nn.Module):
    def __init__(self, a: Arch, keep_mask=False):
        super().__init__()
        self.norm1, self.attention = make_norm(a, a.d), Attention(a, keep_mask)
        self.norm2, self.feed_forward = make_norm(a, a.d), feed_forward(a)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class OpenModel(nn.Module):
    """One pre-norm decoder for all three families; the Arch decides each part."""

    def __init__(self, a: Arch, keep_mask=False):
        super().__init__()
        self.a = a
        self.token = nn.Embedding(a.vocab, a.d)
        if a.position == "learned":
            self.position = nn.Embedding(a.context, a.d)
        self.blocks = nn.ModuleList(Block(a, keep_mask) for _ in range(a.layers))
        self.norm = make_norm(a, a.d)
        self.head = nn.Linear(a.d, a.vocab, bias=False)
        if a.tied:
            self.head.weight = self.token.weight

    def forward(self, ids):
        x = self.token(ids)
        if self.a.position == "learned":
            x = x + self.position(torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def on_meta(a: Arch, keep_mask=False):
    """The model at full size, with shapes and no memory."""
    with torch.device("meta"):
        return OpenModel(a, keep_mask)


def numel(model) -> int:
    """Parameters, each tensor once: a tied matrix is one tensor read twice."""
    return sum(p.numel() for p in model.parameters())


def saved(model) -> int:
    """Values a checkpoint of this module would hold: its persistent state, a tied tensor once."""
    tensors = {id(t): t for t in model.state_dict(keep_vars=True).values()}
    return sum(t.numel() for t in tensors.values())
