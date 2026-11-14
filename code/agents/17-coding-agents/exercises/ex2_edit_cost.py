"""Exercise 2: the tokens a fix costs as a search-and-replace edit and as the whole file, for
every bug the stand-in can fix."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from fixes import a_fix  # noqa: E402
from lab.agent import count_tokens  # noqa: E402
from lab.toyrepo import BUGS  # noqa: E402
from repos import fresh  # noqa: E402

pairs = []
for bug in BUGS:
    repo, sb = fresh(bug.id)
    _, patch = a_fix(repo, sb)
    if patch:
        whole = sb.read_text(patch.path).replace(patch.old, patch.new, 1)
        pairs.append((bug.id, patch.tokens, count_tokens(whole)))
edit, whole = [p[1] for p in pairs], [p[2] for p in pairs]
print(f"{len(pairs)} fixes: edit {min(edit)} to {max(edit)} tokens, mean {sum(edit) / len(edit):.0f};"
      f" whole file {min(whole)} to {max(whole)}, mean {sum(whole) / len(whole):.0f}")
print(f"the whole file costs {sum(whole) / sum(edit):.1f} times the edit")
