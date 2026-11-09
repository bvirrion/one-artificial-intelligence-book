import runpy
import tempfile
from functools import partial
from pathlib import Path

from lab.engine_ctl import ENGINE, Engine
from lab.export import export_weights, latency_model, order
from lab.loadgen import replay

test = runpy.run_path("steps/s01_acceptance.py")  # its functions, without its main
MODEL = test["MODEL"]
EDITS = {  # a mutant: the file, the text it changes, and what it puts instead
    "position off by one": ("worker.cpp", "m.position[rows[r].position * d",
                            "m.position[std::max(rows[r].position - 1, 0) * d"),
    "leaked block": ("worker.cpp", "            for (int b : s->table) kv.drop(b);\n", ""),
    "unchained hash": ("worker.cpp", "s->hashes.push_back(h = chain(h,",
                       "s->hashes.push_back(chain(h,"),
    "no admission limit": ("router.rs", "if st.flight + st.queue.len() >= most", "if false"),
}
names = order(MODEL.cfg)
q = names.index("blocks.0.attention.query.weight")
k = names.index("blocks.0.attention.key.weight")
names[q], names[k] = names[k], names[q]  # two arrays of one shape, in each other's place
steady, burst = test["load"]()
refs = {i: test["reference"](r) for i, r in enumerate(steady + burst)}  # once, for all seven
with tempfile.TemporaryDirectory() as tmp:
    weights = {"swapped weights": export_weights(MODEL, Path(tmp) / "swapped.oaiw", names),
               "stale file": export_weights(latency_model(MODEL.cfg, seed=2),
                                            Path(tmp) / "stale.oaiw")}
    for name in test["MUTANTS"]:
        source = Path(tmp) / name.replace(" ", "-")
        source.mkdir()
        for file in ("worker.cpp", "router.rs"):
            text = (ENGINE / file).read_text(encoding="utf8")
            if EDITS.get(name, ("",))[0] == file:
                assert EDITS[name][1] in text
                text = text.replace(EDITS[name][1], EDITS[name][2])
            (source / file).write_text(text, encoding="utf8")
        client = partial(replay, closed=True) if name == "closed-loop client" else replay
        with Engine(source=source, weights=weights.get(name)) as engine:
            checks = test["accept"](client, refs)[0]
        caught = ", ".join(c for c, ok in checks.items() if not ok) or "nothing"
        print(f"{name:20} caught by: {caught}")
