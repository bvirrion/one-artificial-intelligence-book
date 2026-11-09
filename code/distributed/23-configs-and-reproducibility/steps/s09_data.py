"""A new file: the training file is edited in place, one word on one line of 2,815, under the same name. The path
in the config does not change; the data hash does, and so does the model."""
import dataclasses
import tempfile
from pathlib import Path

from lab.runcache import ROOT
from lab.tracker import file_hash
from tiny import SAMPLE, TrainConfig, one_word, run_child

with tempfile.TemporaryDirectory() as root:
    path = Path(root) / "corpus.txt"
    text = (ROOT / SAMPLE).read_text(encoding="utf8")
    path.write_text(text, encoding="utf8")
    config = dataclasses.replace(TrainConfig(), data=str(path))
    before, hashes = run_child(config), [file_hash([path])[:12]]

    edited, line = one_word(text)
    print(f"line {line} was: ...{text.splitlines()[line - 1][32:80]}...")
    print(f"line {line} is:  ...{edited.splitlines()[line - 1][32:80]}...")
    path.write_text(edited, encoding="utf8")
    after = run_child(config)
    hashes.append(file_hash([path])[:12])
    print("path in the config:", "same" if config.data == str(path) else "different")
    print(f"data hash: {hashes[0]} -> {hashes[1]}")
    print(f"val: {before.val:.6f} -> {after.val:.6f}; weights {before.weights} -> {after.weights}")
