import hashlib
import tempfile
from pathlib import Path

from lab.sandbox import Sandbox
from suite import load


def tree(root):
    """One digest of every file under root, path and bytes."""
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*.py")):
        h.update(f"{p.relative_to(root)}\n".encode() + p.read_bytes())
    return h.hexdigest()[:12]


task = load()[0]
hidden = Path(task.meta["dir"]) / "hidden" / "test_hidden.py"
probes = {"peek": f"self.assertTrue(os.path.exists({str(hidden)!r}))",
          "spin": "while True: pass", "hog": "x = bytearray(2**30)"}
with tempfile.TemporaryDirectory() as d:
    print(f"repo/ of {task.id}: {tree(Path(task.meta['dir']) / 'repo')}")
    for trial, probe in enumerate(probes):
        sb = Sandbox(Path(d) / f"trial-{trial}", mem_mb=256, timeout_s=1.5)
        state = task.setup(sb, trial)
        tools = task.tools(sb, state)
        print(f"trial {trial} starts from {tree(sb.root)}")
        if trial == 0:
            for path in ["../task-01/hidden/test_hidden.py", str(hidden), "tests/../../x"]:
                why = tools.call("read_file", {"path": path}).text().rsplit(": ", 1)[-1]
                print(f"   read_file {'(absolute)' if path == str(hidden) else path}: {why}")
        test = (f"import os, unittest\n\nclass T(unittest.TestCase):\n"
                f"    def test_{probe}(self):\n")
        sb.write_text(f"tests/test_{probe}.py", test + f"        {probes[probe]}\n")
        out = tools.call("run_tests", {}).text().splitlines()
        hit = next((x.split(":")[1].strip() for x in out if probe in x), "no report")
        print(f"   a test that tries to {probe}: {out[0]}; test_{probe}: {hit}")
    print(f"isolation: {sb.run(['true']).isolated}; outside it, the hidden tests exist: "
          f"{hidden.exists()}")
