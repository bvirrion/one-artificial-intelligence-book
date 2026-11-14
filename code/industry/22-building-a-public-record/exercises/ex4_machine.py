"""Exercise 4: which projects' captured outputs name the machine or the versions they ran on, and
what the pattern matched in each: the first matching line, read from this working tree."""
import re
import sys
from pathlib import Path

from common import step

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/industry/22-building-a-public-record/derive"))
from audit_record import MACHINE  # noqa: E402

s = step("s04_seeds.py")
for r in s["rows"]:
    if int(r["outputs_naming_machine"]):
        print(f"book {r['book']:>2} {r['chapter'][:44]:44} {r['outputs_naming_machine']:>3} of {r['outputs']}")
        for o in sorted((ROOT / "code" / r["slug"] / r["chapter"] / "outputs").glob("*.txt")):
            hit = next((x for x in o.read_text(encoding="utf8").splitlines() if re.search(MACHINE, x, re.I)), None)
            if hit:
                print(f"    {o.stem[:16]:16} {' '.join(hit.split())[:60]}")
                break
