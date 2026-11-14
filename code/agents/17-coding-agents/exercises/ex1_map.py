"""Exercise 1: the repository map at several budgets: lines shown, definitions shown, and the
tokens of the files it stands for."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import count_tokens  # noqa: E402
from lab.coder import repo_map  # noqa: E402
from repos import fresh  # noqa: E402

repo, sb = fresh()
files = sum(count_tokens(sb.read_text(p)) for p in sb.files("shop"))
full = repo_map(sb)
print(f"the files of shop/: {files} tokens; the full map: {count_tokens(full)} tokens, "
      f"{len(full.splitlines())} lines, {full.count('def ')} definitions")
for budget in (100, 200, 400, 800):
    m = repo_map(sb, budget=budget)
    shown = [x for x in m.splitlines() if not x.startswith("[")]
    print(f"budget {budget:3}: {count_tokens(m):4} tokens, {len(shown):2} lines, "
          f"{m.count('def '):2} definitions")
plain = repo_map(sb, width=40)
print(f"lines cut to 40 characters: {count_tokens(plain)} tokens, {plain.count('def ')} definitions")
