import sys
from pathlib import Path

from lab.base_model import base_report
from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from codedata import functions, split  # noqa: E402

train, held = split()
print(f"code sample: {len(train):,} training characters, {len(held):,} validation")
print(f"validation functions that parse alone: {len(functions(held))}")

tok = load_tokenizer()
ids = tok.encode(held)
print(f"prose tokeniser on validation code: {len(ids):,} tokens, "
      f"{len(held) / len(ids):.3f} characters per token")
print(f"prose tokeniser on validation prose: "
      f"{base_report('small')['chars_per_token']:.3f} characters per token")

line = "\n        return np.sqrt(var) * 252"
pieces = [tok.token_text(i) for i in tok.encode(line)]
print(f"{len(pieces)} tokens:", pieces[:13], "...")
