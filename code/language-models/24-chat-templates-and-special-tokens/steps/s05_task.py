import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from dialogues import make  # noqa: E402
from harness import chat, chat_model  # noqa: E402
from serve import accuracy, answers  # noqa: E402

tok = load_tokenizer()
for m in make(3, seed=1)[2]:
    print(m)
r = chat()  # a SMALL GPT from scratch on 4,096 dialogues, 1,500 steps of 64
print("step  loss:", "  ".join(f"{s} {loss:.3f}" for s, loss in r["curve"][::2]))
print(f"laptop {r['seconds']:.0f} s")
model, test = chat_model(), make(512, seed=2)  # 512 dialogues from another seed
for d, (text, stopped) in zip(test[:3], answers(model, tok, test[:3]), strict=True):
    print(f"  {d[-2]['content']!r:16} -> {text!r:9} stopped: {stopped}")
a = accuracy(model, tok, test)
print(f"accuracy {a['all']:.3f} (repeat {a['repeat']:.3f}, add {a['add']:.3f});"
      f" stopped {a['stopped']:.3f}")
