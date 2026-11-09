import sys
from pathlib import Path

from lab.base_model import base_model
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import pair_models  # noqa: E402
from slices import document_starts, token_losses  # noqa: E402

corpus = load_corpus()
models = dict(zip(("generalist", "specialist"), pair_models(), strict=True))
models["base"] = base_model("base")[0]
starts = {name: document_starts(model, corpus) for name, model in models.items()}
cut = {name: token_losses(model, corpus.val) for name, model in models.items()}
print(f"{starts['base'][2]} validation documents longer than a window")
print(" " * 34 + "generalist  specialist        base")
early = [x[at < 10].mean() for x, _, at in cut.values()]
rows = {"first 10 tokens of a document": [first for first, _, _ in starts.values()],
        "the rest of its first window": [rest for _, rest, _ in starts.values()],
        "first 10 of a window cut anywhere": early,
        "the whole validation text": [x.mean() for x, _, _ in cut.values()]}
for label, values in rows.items():
    print(f"{label:33s}" + "".join(f"{v:12.3f}" for v in values))
