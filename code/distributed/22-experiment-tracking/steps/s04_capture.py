"""A new file: what the tracker records without being told: the code files the process imported, their hash, the
data's hash, the environment and the command. Then a code hash that sees only part of the code."""
import tempfile
from pathlib import Path

from lab import tracker
from tiny import DEFAULT

with tempfile.TemporaryDirectory() as root:
    data = Path(root) / "corpus.txt"
    data.write_text("one course\n")
    record = tracker.start_run(root, "capture", DEFAULT, data=[data]).record
    print("code files:", [Path(f).name for f in record["code_files"]])
    print("environment:", record["environment"])
    print("command:", record["command"])
    before = record["data"]
    data.write_text("one course!\n")
    print("data hash changes when one byte changes:", tracker.file_hash([data]) != before)

    script, helper = Path(root) / "train.py", Path(root) / "helper.py"  # a script and the module it imports
    script.write_text("from helper import LR\n")
    helper.write_text("LR = 3e-3\n")
    partial, full = tracker.file_hash([script]), tracker.file_hash([script, helper])
    helper.write_text("LR = 1e-2\n")  # the change that matters is in the helper
    print("hash of the script alone changes:", tracker.file_hash([script]) != partial)
    print("hash of every imported file changes:", tracker.file_hash([script, helper]) != full)
