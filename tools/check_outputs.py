#!/usr/bin/env python3
"""The output gate: no printed output is typed by hand.

Every \\omoutput{path}{...} in parts/ must name a file under outputs/ whose step still exists, and rerunning
that step must reproduce the file byte for byte. Exact digits hold only on the machine that wrote the book
(same pins as tools/test_code.sh); CI tests behaviour within tolerances instead (tests/test_behaviour.py).

    tools/check_outputs.py                     every chapter, rerun
    tools/check_outputs.py language-models/07  only the outputs under code/language-models/07* (a prefix,
                                               so inference/1 is ch. 1 and ch. 10-19, inference/01 ch. 1)
    tools/check_outputs.py --no-run            only check that the files exist and that no step is unprinted

A step listed in steps/MEASURED.txt prints timings: its rerun must match with the digits masked, and the caption of
its \\omoutput must say ``laptop'', so that a reader knows what machine the timings describe. A stem marked
`verdicts` there has its borderline verdict words masked too (capture_output.mask_verdicts).
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from capture_output import (  # noqa: E402
    find_step,
    mask,
    mask_verdicts,
    measured_stems,
    missing_tools,
    run_step,
    verdict_stems,
)


def caption_after(src: str, pos: int) -> str:
    """The balanced {...} group that starts at src[pos]."""
    depth = 0
    for i in range(pos, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[pos + 1:i]
    return ""


def main() -> int:
    # Real argument parsing: before it, `--help` was ignored and started a rerun of every chapter.
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("selector", nargs="?", default="",
                    help="a prefix under code/, such as inference or language-models/07")
    ap.add_argument("--no-run", action="store_true", help="check files and captions only, rerun nothing")
    opts = ap.parse_args()
    sel = "code/" + opts.selector.removeprefix("code/") if opts.selector else ""
    run = not opts.no_run
    bad = n = 0
    seen = set()
    for tex in sorted((ROOT / "parts").rglob("*.tex")):
        src = tex.read_text(encoding="utf8")
        for m in re.finditer(r"\\omoutput(?:\[[^\]]*\])?\{([^}]*)\}", src):
            path = ROOT / m.group(1)
            if sel and not m.group(1).startswith(sel):
                continue
            n += 1
            chapter = path.parent.parent
            measured = path.stem in measured_stems(chapter)
            if measured and "laptop" not in caption_after(src, m.end()):
                print(f"NO LAPTOP {tex.relative_to(ROOT)}: {m.group(1)} is measured, and its caption must say on what")
                bad += 1
            if path in seen:
                continue
            seen.add(path)
            step = find_step(chapter, path.stem)
            if path.parent.name != "outputs" or not path.exists() or step is None:
                print(f"MISSING  {tex.relative_to(ROOT)}: {m.group(1)} (needs the output file and its step)")
                bad += 1
                continue
            lacking = missing_tools(step) if run else []
            if lacking:
                print(f"NOT RERUN {m.group(1)} (no {' '.join(lacking)} on this machine)")
            elif run:
                want = run_step(chapter, step)
                have = path.read_text(encoding="utf8")
                if measured:
                    want, have = mask(want), mask(have)
                    if path.stem in verdict_stems(chapter):
                        want, have = mask_verdicts(want), mask_verdicts(have)
                if want != have:
                    bad += 1
                    print(f"DIFFERS  {m.group(1)}")
                    for a, b in zip(have.splitlines(), want.splitlines(), strict=False):
                        if a != b:
                            print(f"   printed: {a}\n   rerun:   {b}")
                            break
                    else:
                        print(f"   {len(have.splitlines())} printed lines against {len(want.splitlines())} on rerun")
    print(f"{n} outputs checked ({len(seen)} files{', rerun' if run else ''}), {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
