import dataclasses
import sys
from pathlib import Path

import torch
from lab import checks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from release import GPT2, OpenModel, count, numel, on_meta, read, saved, show  # noqa: E402

full = read(GPT2)
print(show(full))
model = on_meta(full)  # shapes only: no memory is allocated
print(f"built at full size on {model.token.weight.device}: {numel(model):,} parameters, "
      f"formula {count(full)['total']:,}")
print(f"values in a checkpoint: {saved(model):,}; keeping the masks as the old file did: "
      f"{saved(on_meta(full, keep_mask=True)):,}")

tiny = dataclasses.replace(full, vocab=528, d=96, context=64, ff=4 * 96)
torch.manual_seed(0)
small = OpenModel(tiny)
print(f"tiny: d={tiny.d}, {tiny.layers} layers of {tiny.heads} heads, "
      f"vocabulary {tiny.vocab}: "
      f"{numel(small):,} parameters, formula {count(tiny)['total']:,}")
print("head and token table are one tensor:", small.head.weight is small.token.weight)
checks.assert_causal(small, tiny.vocab, length=16)
print("assert_causal: passed")
