# The same source under four sets of compiler flags: time per token, and parity with PyTorch at each.
set -e
ENGINE=../../../.lab-cache/engine
python - "$ENGINE/torch.bin" <<'PY'
import sys

import torch
from lab.base_model import base_model
from lab.kv import generate_cached

model, _ = base_model()
ids = generate_cached(model, torch.tensor([[330, 428, 291, 259, 262, 109, 403, 434]]), 120, temperature=0)
with torch.no_grad():
    model(ids)[0].numpy().astype("<f4").tofile(sys.argv[1])  # PyTorch's logits at all 128 positions
PY
for FLAGS in "-O2" "-O3" "-O3 -march=haswell" "-O3 -march=haswell -ffast-math"; do
    g++ -std=c++20 $FLAGS -o "$ENGINE/forward" steps/s08_forward.cpp
    TIME=$(OAI_TIME=1 "$ENGINE/forward" "$ENGINE/base.oaiw" "$ENGINE/logits.bin" | tail -1)
    python - "$ENGINE/torch.bin" "$ENGINE/logits.bin" "$FLAGS" "$TIME" <<'PY'
import sys

import numpy as np

ref, got = (np.fromfile(f, dtype="<f4").reshape(128, 528) for f in sys.argv[1:3])
same = (got[7:-1, :512].argmax(axis=1) == ref[7:-1, :512].argmax(axis=1)).all()
print(f"{sys.argv[3]:30} {sys.argv[4]:18}  largest difference {np.abs(got - ref).max():.1e}  tokens equal: {same}")
PY
done
