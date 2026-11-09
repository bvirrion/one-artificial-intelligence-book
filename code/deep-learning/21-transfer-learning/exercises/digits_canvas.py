"""Exercise 8: the digits of s14 pasted at random on a 16 x 16 canvas. Does transfer help now?"""
from pathlib import Path

from lab.images import on_canvas

STEP = Path(__file__).resolve().parent.parent / "steps" / "s14_digits.py"
source = STEP.read_text(encoding="utf8")
marker = "mean, std = train_x.mean(), train_x.std()\n"
canvas = ("train_x, test_x = on_canvas(train_x, 16, seed=1), on_canvas(test_x, 16, seed=2)\n")
namespace = {"__name__": "exercise", "on_canvas": on_canvas}
exec(compile(source.replace(marker, canvas + marker), "s14_digits", "exec"), namespace)  # noqa: S102
