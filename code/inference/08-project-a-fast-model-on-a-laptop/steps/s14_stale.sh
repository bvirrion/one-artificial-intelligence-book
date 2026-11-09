# The model changes (30 % of each matrix's smallest weights set to zero), is exported, and the engine is not told.
set -e
ENGINE=../../../.lab-cache/engine
g++ -std=c++20 -O2 -o "$ENGINE/forward" steps/s08_forward.cpp
NEW=$(python - "$ENGINE/new_ids.bin" <<'PY'
import sys

import torch
from lab.base_model import base_model
from lab.export import export_weights

model, _ = base_model()
with torch.no_grad():
    for name, p in model.named_parameters():
        if p.dim() == 2:
            p[p.abs() <= p.abs().flatten().kthvalue(int(0.3 * p.numel())).values] = 0
ids = [330, 428, 291, 259, 262, 109, 403, 434]
for _ in range(120):
    with torch.no_grad():
        ids.append(int(model(torch.tensor([ids]))[0, -1, :512].argmax()))
torch.tensor(ids).numpy().tofile(sys.argv[1])  # the new model's tokens, for the comparison below
print(export_weights(model).stem)  # its file is named by its digest
PY
)
echo "the new model was exported as $NEW.oaiw; base.oaiw still points to the old one"
"$ENGINE/forward" "$ENGINE/base.oaiw" "$ENGINE/logits.bin"
python - "$ENGINE/new_ids.bin" "$ENGINE/logits.bin" <<'PY'
import sys

import numpy as np

new = np.fromfile(sys.argv[1], dtype=np.int64)[8:]
old = np.fromfile(sys.argv[2], dtype="<f4").reshape(128, 528)[7:-1, :512].argmax(axis=1)
print(f"tokens the new model would write: {(new == old).sum()} of 120")
PY
echo "with the expected digest given to the loader:"
"$ENGINE/forward" "$ENGINE/base.oaiw" "$ENGINE/logits.bin" "$NEW" || echo "exit status $?"
