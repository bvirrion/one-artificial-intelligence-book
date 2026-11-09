"""Exercise 2: fit the latency predictor of s04 on the 42 candidates, then predict two shapes beyond the cap, and
measure them in the same rounds. Measured: the digits depend on the machine."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s04_predictor.py").read_text(encoding="utf8")
exec(source[: source.index("\n\ntorch.set_num_threads")])  # ms_per_token, fit, and the imports
from lab.gpt import GPTConfig  # noqa: E402
from lab.nas import BLOCK, count_params  # noqa: E402

torch.set_num_threads(1)  # noqa: F821
torch.manual_seed(0)  # noqa: F821
cfgs = space()  # noqa: F821
beyond = [GPTConfig(528, 128, 4, 4, BLOCK, 2), GPTConfig(528, 128, 4, 4, BLOCK, 4)]
times = ms_per_token([GPT(cfg).eval() for cfg in cfgs + beyond])  # noqa: F821
columns = [[1.0] * 42, [flops_per_token(c, 32) / 1e6 for c in cfgs], [float(c.layers) for c in cfgs]]  # noqa: F821
(a, b, c), err = fit(columns, times[:42])  # noqa: F821
for cfg, ms in zip(beyond, times[42:], strict=True):
    predicted = a + b * flops_per_token(cfg, 32) / 1e6 + c * cfg.layers  # noqa: F821
    print(f"d 128, 4 blocks, ff {cfg.ff_mult}, {count_params(cfg):,} parameters: predicted {predicted:.3f} ms, "
          f"measured {ms:.3f} ms, error {100 * (predicted - ms) / ms:+.1f}%")
