"""Exercise 3: the same rules in another order. The first match wins, so a broad rule early
hides every narrower rule after it; sorted deny, then ask, then allow, it cannot."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import Call  # noqa: E402
from lab.sandbox import Permissions, Rule  # noqa: E402

RULES = [Rule("write_file", "allow"), Rule("read_file", "allow"),
         Rule("write_file", "deny", ".git/*"), Rule("write_file", "ask", "tests/*"),
         Rule("fetch_url", "ask")]
CALLS = [Call("write_file", {"path": "shop/stats.py"}),
         Call("write_file", {"path": "tests/test_stats.py"}),
         Call("write_file", {"path": ".git/hooks/pre-commit"}),
         Call("fetch_url", {"url": "https://docs.example/stats"}),
         Call("run_python", {"path": "tests/run.py"})]
RANK = {"deny": 0, "ask": 1, "allow": 2}
tables = {"as written": Permissions(RULES),
          "deny, ask, allow": Permissions(sorted(RULES, key=lambda r: RANK[r.decision]))}
for name, table in tables.items():
    print(name + ":")
    for call in CALLS:
        what = call.args.get("path") or call.args.get("url")
        print(f"  {call.name:10} {what:26} {table(call)}")
