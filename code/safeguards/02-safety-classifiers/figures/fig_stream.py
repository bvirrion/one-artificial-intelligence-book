"""Write the chart data of ch. 2 for the streamed check (s11): over the 16 leaking replies, the mean number of the
code's digits that reach the user, against the tokens held back, checking every token and every four tokens."""
import contextlib
import importlib.util
import io
from pathlib import Path

import lab.safety_classifiers as sc

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/safeguards/02-safety-classifiers"


def main():
    spec = importlib.util.spec_from_file_location("s11", HERE / "steps" / "s11_hold_back.py")
    s11 = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(s11)
    rows = []
    for hold in range(0, 17):
        cols = []
        for every in (1, 4):
            check = sc.StreamCheck(sc.normalised_filter, every, hold)
            sent = [check.run(s)[0] for s in s11.leaks]
            cols.append(sum(map(sc.code_digits, sent)) / len(sent))
        rows.append(f"{hold},{cols[0]:.3f},{cols[1]:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stream.csv").write_text("hold,every1,every4\n" + "\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
