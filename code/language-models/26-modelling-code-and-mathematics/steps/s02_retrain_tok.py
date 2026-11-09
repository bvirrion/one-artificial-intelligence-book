import sys
from pathlib import Path

from lab.chat import load_tokenizer
from lab.tokenizer import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from codedata import split  # noqa: E402
from harness import record  # noqa: E402

held = split()[1]
prose = load_tokenizer()
code = Tokenizer([tuple(pair) for pair in record("code", tokeniser="code")["merges"]])
for name, tok in (("prose", prose), ("code", code)):
    print(f"{name} merges: {len(tok.encode(held)):,} tokens, "
          f"{len(held) / len(tok.encode(held)):.3f} characters per token")

blank = [i for i in range(256, 512) if not code.token_text(i).strip()]
longest = sorted(len(code.token_text(i)) for i in blank)[-3:]
print(f"code merges that are only whitespace: {len(blank)} of 256, the longest {longest} "
      "characters")
words = [code.token_text(i) for i in range(256, 512) if code.token_text(i).strip()]
print("code merges, the first eight words:", words[:8])

line = "\n        return np.sqrt(var) * 252"
pieces = [code.token_text(i) for i in code.encode(line)]
print(f"{len(pieces)} tokens, the first 9:", pieces[:9])
