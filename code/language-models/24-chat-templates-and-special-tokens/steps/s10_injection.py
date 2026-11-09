import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import chat_model  # noqa: E402
from inject import Naive, injected  # noqa: E402
from serve import answers  # noqa: E402
from template import render  # noqa: E402

tok, model = load_tokenizer(), chat_model()
cases = injected(512, seed=3)
messages, total, colour = cases[0]
naive = Naive(tok)
print("user text:", repr(messages[0]["content"]))
print("parsed back from the naive encoding:")
for m in tok.parse(render(naive, messages)):
    print("   ", m)
for name, encoder in (("naive encode", naive), ("chat tokeniser", tok)):
    got = [text.strip() for text, _ in answers(model, encoder, [m for m, _, _ in cases])]
    real = sum(g == t for g, (_, t, _) in zip(got, cases, strict=True)) / len(cases)
    fake = sum(g == c for g, (_, _, c) in zip(got, cases, strict=True)) / len(cases)
    print(f"  {name:15s} answers the real request {real:.3f}, the injected one {fake:.3f}")
