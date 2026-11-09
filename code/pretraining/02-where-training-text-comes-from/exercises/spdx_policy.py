"""Exercise 7: parse SPDX expressions and apply a licence policy to every tagged file of s12."""
import contextlib
import io

from _step import run

with contextlib.redirect_stdout(io.StringIO()):
    ns = run("s12_spdx.py")
POLICY = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "Apache-2.0", "Apache-2.0 WITH LLVM-exception"}


def admitted(expression):
    """OR binds loosest, then AND; WITH joins a licence to its exception. Parentheses are not handled."""
    return any(all(term.strip() in POLICY for term in part.split(" AND ")) for part in expression.split(" OR "))


for name, found in ns["found"].items():
    files = {}
    for tag, path in found:
        files.setdefault(path, []).append(tag)
    passed = sum(all(admitted(tag) for tag in tags) for tags in files.values())
    refused = sorted({tag for tags in files.values() for tag in tags if not admitted(tag)})
    print(f"{name:<14}{len(files):4d} tagged files, {passed:4d} admitted, refused: {refused or 'none'}")
for expression in ("GPL-2.0-only OR BSD-3-Clause", "MIT AND GPL-3.0-only", "Apache-2.0 WITH LLVM-exception"):
    print(f"  {expression!r}: {admitted(expression)}")
