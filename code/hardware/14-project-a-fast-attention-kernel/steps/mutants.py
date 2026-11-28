"""Mutation testing: a copy of s03_causal.py with one plausible bug put in by a text edit,
written to a temporary file and imported, since Triton reads a kernel's source from its file.
MUTANTS maps a name to the edits."""
import atexit
import importlib.util
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="mutants-"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)

MUTANTS = {
    "no rescale": [("acc = acc * alpha[:, None] + tl.dot(p, v)", "acc = acc + tl.dot(p, v)")],
    "scale 1/d": [("T, d**-0.5,", "T, 1.0 / d,")],
    "no load mask on V": [("v = tl.load(v_ptr + kv, mask=cols[:, None] < T, other=0.0)",
                           "v = tl.load(v_ptr + kv)")],
    "float16 accumulator": [("acc = tl.zeros((BLOCK_M, D), tl.float32)",
                             "acc = tl.zeros((BLOCK_M, D), tl.float16)"),
                            ("acc = acc * alpha[:, None] + tl.dot(p, v)",
                             "acc = (acc * alpha[:, None] + tl.dot(p, v)).to(tl.float16)")],
    "row mask <= T": [("inside = rows[:, None] < T", "inside = rows[:, None] <= T")],
}


def mutant(name):
    """The attention function of s03 with MUTANTS[name]'s edits applied."""
    text = (HERE / "s03_causal.py").read_text()
    for old, new in MUTANTS[name]:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path = TMP / f"mutant_{len(list(TMP.iterdir()))}.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.attention
