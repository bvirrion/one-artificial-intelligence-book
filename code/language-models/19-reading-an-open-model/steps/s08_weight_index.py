import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from release import OLMOE, OLMOE_INDEX, PUBLISHED, on_meta, read  # noqa: E402

size = PUBLISHED["olmoe"]["index_bytes"]  # "total_size" in model.safetensors.index.json
bytes_per = {"bfloat16": 2, "float32": 4}[OLMOE["torch_dtype"]]
print(f"index: {size:,} bytes / {bytes_per} bytes per value = {size // bytes_per:,} values")

RENAME = [  # our module's names -> the release's, applied in order
    (r"^token\.", "model.embed_tokens."), (r"^norm\.", "model.norm."),
    (r"^head\.", "lm_head."),
    (r"^blocks\.", "model.layers."), (r"\.norm1\.", ".input_layernorm."),
    (r"\.norm2\.", ".post_attention_layernorm."), (r"\.attention\.", ".self_attn."),
    (r"\.query\.", ".q_proj."), (r"\.key\.", ".k_proj."),
    (r"\.value\.", ".v_proj."), (r"\.out\.", ".o_proj."), (r"\.feed_forward\.", ".mlp."),
    (r"\.mlp\.router\.", ".mlp.gate."),  # the release calls its router "gate"
    (r"\.experts\.(\d+)\.(gate|up|down)\.", r".experts.\1.\2_proj."),
]


def theirs(name):
    for pattern, new in RENAME:
        name = re.sub(pattern, new, name)
    return re.sub(r"\.\d+\.", ".N.", name)


ours = collections.Counter(theirs(name) for name in on_meta(read(OLMOE)).state_dict())
print(f"tensors: index {sum(OLMOE_INDEX.values()):,}, ours {sum(ours.values()):,}")
for pattern in sorted(set(OLMOE_INDEX) | set(ours)):
    if OLMOE_INDEX.get(pattern) != ours.get(pattern):
        print(f"  differs: {pattern}: index {OLMOE_INDEX.get(pattern)}, "
              f"ours {ours.get(pattern)}")
print("every name pattern matches" if OLMOE_INDEX == dict(ours) else "names differ")
