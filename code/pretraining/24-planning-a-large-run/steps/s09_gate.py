import json
import shutil
import tempfile
from pathlib import Path

from lab.runcache import cache_dir
from lab.runplan import go_no_go

OUT = cache_dir() / "pretraining-24"


def verdict(name, run):
    problems = go_no_go(run)
    print(f"{name}: {'GO' if not problems else 'NO GO'}")
    for problem in problems:
        print(f"  {problem}")


verdict("rehearsal with only its steps scaled", OUT / "rehearsal-steps-only")
verdict("scaled rehearsal", OUT / "rehearsal-scaled")
with tempfile.TemporaryDirectory() as tmp:  # the scaled rehearsal, after a late change to the tokeniser
    run = Path(tmp) / "late-change"
    shutil.copytree(OUT / "rehearsal-scaled", run)
    saved = json.loads((run / "manifest.json").read_text(encoding="utf8"))
    saved["tokenizer"] = "3da2558ffec2"  # as if it had run with the retrained tokeniser of s07
    (run / "manifest.json").write_text(json.dumps(saved), encoding="utf8")
    verdict("scaled rehearsal, tokeniser retrained since", run)
