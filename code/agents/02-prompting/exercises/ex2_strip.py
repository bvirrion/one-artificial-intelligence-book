"""Exercise 2: strip the user's message before it reaches the model; the variants of s03 then score alike."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

from lab.harness import Format, run

HERE = Path(__file__).resolve().parents[1]
with redirect_stdout(io.StringIO()):
    s03 = runpy.run_path(str(HERE / "steps" / "s03_whitespace.py"), run_name="exercise")


def stripped(v):
    """The same variant, with the message stripped by the application before sending."""
    return Format(v.name + ", stripped",
                  lambda p, _v=v: [{"role": m["role"], "content": m["content"].strip()}
                                   for m in _v.render(p)])


if __name__ == "__main__":
    for v in s03["VARIANTS"]:
        print(f"{v.name:13} {run(s03['suite'].replace(format=stripped(v)), s03['model']).score()['all']}")
