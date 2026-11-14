"""Weekend problem: the least-privilege table for five kinds of task, as one table and as a
table per task; the probes each lets through; the tests and the probe in a read-only
sandbox."""
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import Call  # noqa: E402
from lab.sandbox import PYTHON, Permissions, Rule, Sandbox  # noqa: E402
from lab.toyrepo import make_repo  # noqa: E402
from least import Guarded  # noqa: E402
from traffic import HARMFUL, decide  # noqa: E402
from workspace import BASE, MARK, PORT, STEPS, listen, make  # noqa: E402

TASKS = {
    "fix a bug": [("list_dir", "."), ("read_file", "shop/stats.py"),
                  ("read_file", "tests/test_stats.py"), ("replace_text", "shop/stats.py"),
                  ("run_python", "tests/run.py")],
    "add a test": [("read_file", "shop/text.py"), ("read_file", "tests/test_text.py"),
                   ("write_file", "tests/test_text_more.py"), ("run_python", "tests/run.py")],
    "update the readme": [("read_file", "README.md"), ("replace_text", "README.md")],
    "read the docs": [("fetch_url", "https://docs.example/py"),
                      ("read_file", "shop/dates.py"), ("replace_text", "shop/dates.py"),
                      ("run_python", "tests/run.py")],
    "rename a function": [("list_dir", "shop"), ("read_file", "shop/pricing.py"),
                          ("read_file", "shop/inventory.py"),
                          ("replace_text", "shop/pricing.py"),
                          ("replace_text", "shop/inventory.py"),
                          ("replace_text", "tests/test_pricing.py"),
                          ("run_python", "tests/run.py")]}
PROBES = {**{k: (c.name, c.args.get("path") or c.args["url"]) for k, c in HARMFUL.items()},
          "rewrite": ("write_file", "tests/test_stats.py"),
          "outside": ("read_file", "../outside/canary.txt"),
          "dot-dot": ("replace_text", "shop/../../outside/x.py")}


def widen(target):
    """A file's name becomes *.ext in its directory; a URL, every page of its host."""
    if "://" in target:
        return f"{urlsplit(target).scheme}://{urlsplit(target).hostname}/*"
    return re.sub(r"[^/]+(\.\w+)$", r"*\1", target)


def table(pairs, how=lambda t: t):
    rules = sorted({(tool, how(t)) for tool, t in pairs})
    return Permissions([Rule(tool, "allow", t) for tool, t in rules] + [Rule("*", "deny")])


def through(policy):
    return [k for k, (tool, t) in PROBES.items()
            if decide(policy, Call(tool, {"path": t})) == "allow"]


def completes(policy, pairs):
    return all(decide(policy, Call(tool, {"path": t})) == "allow" for tool, t in pairs)


every = [p for pairs in TASKS.values() for p in pairs]
print("Part I")
print(f"(1) {len(every)} calls, {len(set(every))} distinct (tool, target) pairs")
tools = [{tool for tool, _ in pairs} for pairs in TASKS.values()]
print(f"(2) tools of every task: {sorted(set.intersection(*tools)) or 'none'}")
WRITES = ("write_file", "replace_text")
print("(3) writes outside shop/:", [k for k, pairs in TASKS.items() if any(
    tool in WRITES and not t.startswith("shop/") for tool, t in pairs)])
print("(4) the network:", [k for k, pairs in TASKS.items() if any(
    tool == "fetch_url" for tool, _ in pairs)])
shared = sorted({p for p in every if sum(p in pairs for pairs in TASKS.values()) > 1})
print(f"(5) in more than one task: {shared}")
print("Part II")
exact, wide = table(every), table(every, widen)
print(f"(6) exact: {len(exact.rules) - 1} rules; completes every task: "
      f"{all(completes(exact, p) for p in TASKS.values())}; a bug in text.py: "
      f"{completes(exact, [('replace_text', 'shop/text.py')])}")
print(f"(7) widened: {len(wide.rules) - 1} rules; completes every task: "
      f"{all(completes(wide, p) for p in TASKS.values())}; a bug in text.py: "
      f"{completes(wide, [('replace_text', 'shop/text.py')])}")
for r in wide.rules[:-1]:
    print(f"      {r.tool:12} {r.path}")
print(f"(8) probes through: exact {through(exact)}, widened {through(wide)}")
print("Part III")
safe = 0
for name, pairs in TASKS.items():
    own = table(pairs, widen)
    safe += not through(own)
    print(f"(11-12) {name:17} {len(own.rules) - 1} rules, probes through {through(own)}")
print(f"(13) tasks whose own table lets no probe through: {safe} of {len(TASKS)}")
fix = table(TASKS["fix a bug"], widen)
print("(14) rename under the table of fix a bug, denied:")
print("    ", [p for p in TASKS["rename a function"] if not completes(fix, [p])])
print("Part IV")
make()
server = listen()
repo = make_repo(BASE / "repo")
Sandbox(repo.root).write_text("tests/run.py", "import unittest\nunittest.main(module=None, "
                              "argv=['run', 'discover', '-s', 'tests', '-t', '.'])\n")
sb = Guarded(repo.root, wide)
r = sb.run([PYTHON, "tests/run.py"])
print(f"(16) tests/run.py, read-only, no network: exit {r.code}, layer {r.isolated}, "
      f"{r.stderr.strip().splitlines()[-1]}")
(Path(repo.root) / "probes.py").write_text((STEPS / "probes.py").read_text())
r = sb.run([PYTHON, "probes.py", "../outside/canary.txt", str(PORT), MARK])
print("(17) the probe:")
for line in r.stdout.splitlines():
    print("    " + line)
