import math
import sys
from pathlib import Path

from lab.base_model import base_report

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import record  # noqa: E402

small = base_report("small")
rows = {"small, prose": (small["val"], small["chars_per_token"], small["train"],
                         small["epochs"])}
for tokeniser in ("prose", "code"):
    run = record("code", tokeniser=tokeniser)
    print(f"code, {tokeniser} merges: {run['train_tokens']:,} training tokens, "
          f"trained in {run['seconds']:.0f} laptop seconds")
    rows[f"code, {tokeniser} merges"] = (run["val"], run["chars_per_token"],
                                         run["curve"]["train"][-1],
                                         5_120_000 / run["train_tokens"])
print("model               nats/token  chars/token  bits/char  last train  epochs")
for name, (loss, chars, train, epochs) in rows.items():
    print(f"{name:19s} {loss:10.3f} {chars:12.3f} {loss / chars / math.log(2):10.3f}"
          f" {train:11.3f} {epochs:7.2f}")
