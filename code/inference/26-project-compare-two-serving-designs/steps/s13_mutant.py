"""The harness tested: design B against B with every step of its workers made longer, by
15 % and by 3 %, three alternating pairs each. It must see the first, and must say that it
cannot see the second."""
import json
import runpy
import tempfile
from pathlib import Path

from lab.engine_ctl import ENGINE

P = runpy.run_path("steps/s08_paired.py")
S, D, N = P["S"], P["D"], P["N"]
STEP = "        step(m, kv, rows, logits);\n"


def slower(directory, factor):
    """lab/engine's sources, each step followed by a busy wait of factor - 1 times it."""
    directory.mkdir()
    for name in ("worker.cpp", "router.rs"):
        text = (ENGINE / name).read_text(encoding="utf8")
        if name == "worker.cpp":
            assert text.count(STEP) == 1
            now = "std::chrono::steady_clock::now() - start"
            wait = f"        for (auto spent = {now}; {now} < spent * {factor};) {{}}\n"
            text = text.replace(STEP, STEP + wait)
        (directory / name).write_text(text, encoding="utf8")
    return directory


if __name__ == "__main__":
    noise = json.loads((D["SAVE"] / "s07_a_vs_a.json").read_text())
    floors = {m: max(abs(d[m]) for d in map(N["relative"], noise)) for m in N["METRICS"]}
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for factor in (1.15, 1.03):
            source = slower(Path(tmp) / str(factor), factor)
            runs = {"B": lambda: D["summary"](*S["run"]("B")),
                    "B'": lambda s=source: D["summary"](*S["run"]("B", source=s))}
            pairs = out[factor] = P["paired"](runs, 3)
            print(f"B' = B with steps {factor - 1:.0%} longer, against B, 3 pairs:")
            P["table"](pairs, "B", "B'", floors)
    D["save"]("s13_mutant", {str(f): [{"order": "".join(p), **p} for p in v]
                             for f, v in out.items()})
