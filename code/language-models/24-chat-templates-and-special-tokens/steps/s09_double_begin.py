import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from dialogues import make  # noqa: E402
from harness import chat_model  # noqa: E402
from serve import accuracy  # noqa: E402

tok, test, model = load_tokenizer(), make(512, seed=2), chat_model()
print("<|begin|> tokens   accuracy   repeat     add   stopped")
for begins in (1, 2, 0):  # the template's own, one more from a library, none
    a = accuracy(model, tok, test, begins=begins)
    print(f"  {begins} {a['all']:20.3f} {a['repeat']:8.3f} {a['add']:7.3f}"
          f" {a['stopped']:9.3f}")
