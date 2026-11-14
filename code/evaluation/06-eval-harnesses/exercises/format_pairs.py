"""Exercise 8: the format change of each model, paired item by item, with its interval."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import paired_diff  # noqa: E402
from lab.harness import run  # noqa: E402
from variants import FORMATS, SUITE, VARIANTS, model  # noqa: E402

chat = SUITE
for name in VARIANTS:
    m = model(name)
    base = list(run(chat, m).per_item("passed").values())
    for f in ("system", "one-shot"):
        other = list(run(chat.replace(format=FORMATS[f]), m).per_item("passed").values())
        t = paired_diff(other, base)
        print(f"{name:<7} {f:<9} - chat  {t.interval.fmt()}  p {t.p:.3g}")
try:
    run(chat, model("B-lora")).compare(run(chat.replace(format=FORMATS["system"]),
                                           model("B-lora")))
except ValueError as error:
    print("compare:", str(error)[:80])
