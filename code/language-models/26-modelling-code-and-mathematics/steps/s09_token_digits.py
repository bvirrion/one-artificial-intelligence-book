import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from adding import answers, exact  # noqa: E402
from arith import line, text_of  # noqa: E402
from harness import model  # noqa: E402

tok = load_tokenizer()
prose = [tok.token_text(i) for i in tok.encode("8475+4520=12995")]
print(f"the prose tokeniser: {len(prose)} tokens,", " ".join(prose))
padded = line(8475, 4520, "padded")
print(f"padded: {len(padded)} ids, {text_of(padded)!r}")
print("pairs:", line(8475, 4520, "pairs"))

print("form    seed  exact for 1 to 5 digits         digits right")
for form in ("plain", "padded", "pairs"):
    for seed in (1, 2) if form != "plain" else (1,):
        net = model("add", form=form, seed=seed)
        rows = [answers(net, form, digits) for digits in range(1, 6)]
        pairs = [(x, y) for r in rows for _, _, text, truth in r
                 for x, y in zip(text.ljust(len(truth))[: len(truth)], truth, strict=True)]
        print(f"{form:7s} {seed:4d}  " + " ".join(f"{exact(r):5.3f}" for r in rows)
              + f"  {sum(x == y for x, y in pairs) / len(pairs):12.3f}")
