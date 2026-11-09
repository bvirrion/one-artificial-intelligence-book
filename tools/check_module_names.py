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
bad = n = 0
for p in pathlib.Path("code").rglob("*.py"):
    if "lab" in p.parts or "target" in p.parts or p.name == "__init__.py":
        continue
    n += 1
    if p.stem in RESERVED:
        print(f"SHADOWS  {p}: {p.stem} is a standard-library or lab module")
        bad += 1
print(f"{n} modules checked, {bad} shadowing a standard-library or lab module")
sys.exit(1 if bad else 0)
