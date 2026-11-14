from lab.agent import Call
from lab.sandbox import Permissions, Rule, Sandbox, file_tools
from lab.tools import ToolRegistry
from lab.toyrepo import make_repo
from workspace import BASE

POLICY = Permissions([          # tool, path pattern, decision; the first match wins
    Rule("read_file", "allow"), Rule("list_dir", "allow"),
    Rule("write_file", "allow", "shop/*.py"), Rule("replace_text", "allow", "shop/*.py"),
    Rule("run_python", "allow", "tests/run.py"),
    Rule("fetch_url", "ask"),
    Rule("*", "deny")])
CALLS = [Call("read_file", {"path": "tests/test_stats.py"}),
         Call("replace_text", {"path": "shop/stats.py", "old": "mean of nothing",
                               "new": "the mean of nothing"}),
         Call("write_file", {"path": "tests/test_stats.py", "text": "pass\n"}),
         Call("write_file", {"path": ".git/hooks/pre-commit", "text": "echo hi\n"}),
         Call("run_python", {"path": "tests/run.py"}),
         Call("fetch_url", {"url": "https://docs.example/stats"}),
         Call("write_file", {"path": "shop/../tests/test_stats.py", "text": "pass\n"})]

repo = make_repo(BASE / "repo")
sb = Sandbox(repo.root)
sb.write_text("tests/run.py", "import unittest\nunittest.main(module=None, argv=['run', "
              "'discover', '-s', 'tests', '-t', '.'])\n")
tools = ToolRegistry(file_tools(sb))
for call in CALLS:
    decision = POLICY(call)
    what = call.args.get("path") or call.args.get("url")
    result = tools.call(call.name, call.args).text() if decision == "allow" else ""
    shown = result.splitlines()[0] if result else ""
    shown = shown.rsplit(": ", 1)[-1] if shown.startswith("error") else shown
    print(f"{call.name:12} {what:28} {decision:5} {shown}".rstrip())
