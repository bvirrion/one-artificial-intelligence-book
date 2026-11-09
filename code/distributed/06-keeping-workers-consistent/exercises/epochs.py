"""Exercise: the run of s07_set_epoch.py on 64 windows for 40 epochs, two windows per rank and step."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s07_set_epoch.py").read_text(encoding="utf8")
line = "WORLD, PER_RANK, BLOCK, WIDTH, EPOCHS, EXAMPLES = 4, 8, 32, 32, 8, 640"
assert line in source
changed = source.replace(line, "WORLD, PER_RANK, BLOCK, WIDTH, EPOCHS, EXAMPLES = 4, 2, 32, 32, 40, 64")
exec(compile(changed, "epochs", "exec"))
