import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from adding import answers, exact  # noqa: E402
from arith import line, text_of  # noqa: E402
from harness import model, record  # noqa: E402

print(repr(text_of(line(8475, 4520, "plain"))))
run = record("add", form="plain")
print(f"plain: {run['train_tokens']:,} training tokens, 3,000 steps, "
      f"validation loss {run['val']:.3f}")
net = model("add", form="plain")
print("digits  exact  right length  right last digit")
for digits in range(1, 6):
    rows = answers(net, "plain", digits)
    length = sum(len(text) == len(truth) for _, _, text, truth in rows) / len(rows)
    last = sum(text[-1:] == truth[-1] for _, _, text, truth in rows) / len(rows)
    print(f"{digits:6d} {exact(rows):6.3f} {length:13.3f} {last:17.3f}")
for a, b, text, truth in answers(net, "plain", 4)[:3]:
    print(f"{a}+{b}= {text}, true {truth}")
