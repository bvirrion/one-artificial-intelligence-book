#!/usr/bin/env python3
"""The step gate: a reader who types only what is printed ends up with the file that really ran.

A chapter's steps live in code/<slug>/<chapter>/steps/sNN_name.py (or .sh, .cpp, .rs). Each step is compared with
the step it grows from:
the previous file by number, unless steps/SEQUENCE.txt says otherwise, with lines such as

    s09_no_mask.py <- s07_train.py      a deliberate break, built from s07 rather than s08
    s12_test.py <- new                  a new file: every line must be printed

Every line added or changed must fall inside a range printed by \\omcode for that step, and each place where lines
were deleted must touch a printed range, so the reader can see it. Every step must be printed at least once.

    tools/check_steps.py [text in the chapter path]
"""
import difflib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sequence(steps_dir: Path, names: list[str]) -> dict[str, str | None]:
    base: dict[str, str | None] = {}
    for prev, cur in zip([None] + names[:-1], names, strict=True):
        base[cur] = prev
    seq = steps_dir / "SEQUENCE.txt"
    if seq.exists():
        for line in seq.read_text(encoding="utf8").splitlines():
            line = line.split("#")[0].strip()
            if line:
                cur, _, parent = (p.strip() for p in line.partition("<-"))
                base[cur] = None if parent == "new" else parent
    return base


def main() -> int:
    sel = sys.argv[1] if len(sys.argv) > 1 else ""
    printed: dict[Path, list[tuple[int, int]]] = {}
    bad = checked = 0
    for tex in sorted((ROOT / "parts").rglob("*.tex")):
        for m in re.finditer(r"\\omcode\{([^}]*)\}\{(\d+)\}\{(\d+)\}", tex.read_text(encoding="utf8")):
            printed.setdefault((ROOT / m.group(1)).resolve(), []).append((int(m.group(2)), int(m.group(3))))
        for m in re.finditer(r"\\omcodes\{([^}]*)\}\{([^}]*)\}", tex.read_text(encoding="utf8")):
            for part in m.group(2).split(","):
                # A book still being written may hold a placeholder (RANGES01) or a
                # single line ("14"). Report it against that book only, instead of
                # crashing every other book's run (2026-11-06: Books 4, 5 and 6 did).
                a, _, b = (x.strip() for x in part.partition("-"))
                b = b or a
                if not (a.isdigit() and b.isdigit()):
                    if not sel or sel in m.group(1):
                        print(f"BAD RANGE {tex.relative_to(ROOT)}: \\omcodes{{{m.group(1)}}}{{{m.group(2)}}}")
                        bad += 1
                    continue
                printed.setdefault((ROOT / m.group(1)).resolve(), []).append((int(a), int(b)))
    for steps_dir in sorted((ROOT / "code").glob("*/*/steps")):
        if sel and sel not in str(steps_dir):
            continue
        names = sorted(p.name for p in steps_dir.glob("s[0-9]*.*") if p.suffix in (".py", ".sh", ".cpp", ".rs", ".cu"))
        if not names:
            continue
        base = sequence(steps_dir, names)
        for name in names:
            path = (steps_dir / name).resolve()
            ranges = printed.get(path, [])
            label = f"{steps_dir.parent.name}/{name}"
            checked += 1
            if not ranges:
                print(f"UNPRINTED {label}")
                bad += 1
                continue
            inside = lambda i, rs=ranges: any(a <= i <= b for a, b in rs)  # noqa: E731
            cur = path.read_text(encoding="utf8").splitlines()
            parent = base.get(name)
            old = (steps_dir / parent).read_text(encoding="utf8").splitlines() if parent else []
            for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(None, old, cur, autojunk=False).get_opcodes():
                if tag == "equal":
                    continue
                if tag in ("insert", "replace"):
                    for j in range(j1, j2):
                        if cur[j].strip() and not inside(j + 1):
                            print(f"NOT SHOWN {label}:{j + 1}: {cur[j]!r} changed since {parent}, printed {ranges}")
                            bad += 1
                elif not (inside(j1) or inside(j1 + 1)):
                    print(f"DELETION  {label}:{j1 + 1}: lines removed since {parent}, not next to a printed range")
                    bad += 1
    print(f"{checked} steps checked, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
