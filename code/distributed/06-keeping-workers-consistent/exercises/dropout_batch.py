"""Exercise: the measurement of s05_dropout.py at 1, 4, 16 and 64 examples per rank."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s05_dropout.py").read_text(encoding="utf8")
line = "D, H, N, WORLD, DRAWS = 16, 64, 256, 4, 400"
assert line in source
for n in (4, 16, 64, 256):
    print(f"{n // 4} examples per rank")
    changed = source.replace(line, f"D, H, N, WORLD, DRAWS = 16, 64, {n}, 4, 400")
    exec(compile(changed, "dropout", "exec"), {"__name__": "dropout"})
