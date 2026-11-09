"""Shared by the figure scripts: a step's definitions, and the output folder."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "reinforcement-learning" / HERE.name


def load(step):
    """The step's text above its last block, executed: its functions and classes, without its prints."""
    names = {"__file__": str(HERE / "steps" / f"{step}.py")}
    exec((HERE / "steps" / f"{step}.py").read_text(encoding="utf8").rsplit("\n\n\n", 1)[0], names)
    return names


def write_rows(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    text = [",".join(header)] + [",".join(x if isinstance(x, str) else str(x) if isinstance(x, int) else f"{x:.4g}"
                                         for x in row) for row in rows]
    (OUT / name).write_text("\n".join(text) + "\n")
