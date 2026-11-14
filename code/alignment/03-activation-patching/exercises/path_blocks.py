"""Exercise 8: head.0.2's effect split by path: through its own block's feed-forward layer, through
blocks 1 to 3 only, or straight to the output."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from lab.assistant import assistant  # noqa: E402
from lab.interp import head_output, hooks, run_with_cache, run_with_patch  # noqa: E402
from pairs import batch, logit_diff, word_pairs  # noqa: E402

model, tok = assistant("base")
clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
_, c = run_with_cache(model, clean, ["head.0.2"])
_, k = run_with_cache(model, corrupt, ["head.0.2"])
delta = head_output(model, 0, 2, c["head.0.2"] - k["head.0.2"])[:, 13]  # the head's change, last position
with torch.no_grad():
    high, low = logit_diff(model(clean), right, wrong), logit_diff(model(corrupt), right, wrong)


def share(logits):
    return ((logit_diff(logits, right, wrong) - low) / (high - low)).mean().item()


def shift(sign):
    def fn(t):
        t = t.clone()
        t[:, 13] += sign * delta
        return t
    return fn


total = share(run_with_patch(model, corrupt, {"head.0.2": ([13], c["head.0.2"][:, [13]])}))
print(f"total effect of head.0.2 at the last position: {total:.2f}")
# through mlp.0 only: mlp.0's output as it is with the head clean, the head itself left corrupted
seen = {}
with torch.no_grad():
    with hooks(model, {"head.0.2": lambda t: torch.cat([t[:, :13], c["head.0.2"][:, 13:]], 1),
                       "mlp.0": lambda t: seen.setdefault("mlp.0", t)}):
        model(corrupt)
via_mlp = share(run_with_patch(model, corrupt, {"mlp.0": ([13], seen["mlp.0"][:, [13]])}))
print(f"through mlp.0 only:        {via_mlp:.2f}")
later = share(run_with_patch(model, corrupt, {"resid.0": shift(+1)}))  # skips mlp.0
print(f"through blocks 1-3 only:   {later:.2f}")
for block in (1, 2, 3):  # block l reads the change; it is taken out again after block l
    patch = {f"resid.{block - 1}": shift(+1), f"resid.{block}": shift(-1)}
    print(f"through block {block} only:   {share(run_with_patch(model, corrupt, patch)):.2f}")
direct = share(run_with_patch(model, corrupt, {"resid.3": shift(+1)}))
print(f"straight to the output:    {direct:.2f}")
