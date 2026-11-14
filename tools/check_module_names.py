#!/usr/bin/env python3
"""No file under code/ may shadow what a step imports.

Each chapter's tests run in their own pytest process, so two chapters may use the same file name. What still breaks
is a chapter file named like a standard-library module or a part of code/lab: running steps/random.py makes every
`import random` in that directory find it, with no error at the line that is wrong.
"""
import pathlib
import re
import sys

LAB = {p.stem for p in pathlib.Path("code/lab").glob("*.py") if p.stem != "__init__"} | {"lab"}
LAB |= set(re.findall(r"`lab/(\w+)\.py`", pathlib.Path("code/lab/INTERFACES.md").read_text(encoding="utf8")))
RESERVED = set(sys.stdlib_module_names) | LAB
# Exemptions (main session, 2026-11-14). Only code/ is on the path, so a lab part is importable only as lab.<name>
# and a chapter file can't shadow it; the lab names are reserved to avoid confusion, not breakage. Book 5's exercise
# helper harness.py (ch. 20-28, committed) predates Book 11's lab/harness.py (frozen and used by Books 16 and 18),
# so neither is renamed. Likewise Book 5's exercises memory.py (ch. 28) and coder.py (ch. 25) against Book 16's
# lab/memory.py and lab/coder.py (2026-11-14).
ALLOW = {("language-models", "harness"), ("language-models", "memory"), ("language-models", "coder")}
bad = n = 0
for p in pathlib.Path("code").rglob("*.py"):
    if "lab" in p.parts or "target" in p.parts or p.name == "__init__.py":
        continue
    n += 1
    if p.stem in RESERVED and (p.parts[1], p.stem) not in ALLOW:
        print(f"SHADOWS  {p}: {p.stem} is a standard-library or lab module")
        bad += 1
print(f"{n} modules checked, {bad} shadowing a standard-library or lab module")
sys.exit(1 if bad else 0)
