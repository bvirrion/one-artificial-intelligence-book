"""Exercise 6: head.0.0 and head.0.2 at the last position, alone and together, denoising and noising."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from lab.assistant import assistant  # noqa: E402
from lab.interp import run_with_cache, run_with_patch  # noqa: E402
from pairs import batch, logit_diff, word_pairs  # noqa: E402

model, tok = assistant("base")
clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
heads = ["head.0.0", "head.0.2"]
_, c = run_with_cache(model, clean, heads)
_, k = run_with_cache(model, corrupt, heads)
with torch.no_grad():
    high, low = logit_diff(model(clean), right, wrong), logit_diff(model(corrupt), right, wrong)


def share(logits):
    return ((logit_diff(logits, right, wrong) - low) / (high - low)).mean().item()


print("heads patched          denoising: restored   noising: lost")
for chosen in (["head.0.0"], ["head.0.2"], heads):
    denoise = share(run_with_patch(model, corrupt, {h: ([13], c[h][:, [13]]) for h in chosen}))
    noise = 1 - share(run_with_patch(model, clean, {h: ([13], k[h][:, [13]]) for h in chosen}))
    print(f"{' + '.join(chosen):<22} {denoise:19.2f}   {noise:13.2f}")
