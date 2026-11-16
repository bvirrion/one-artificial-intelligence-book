"""The blind baseline for speech: chapter 23's assistant with semantic units, on its 300 test
sentences, once with the sentence and once with silence of the same length in its place."""
import importlib.util
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CH23 = Path(__file__).resolve().parents[2] / "23-audio-inside-language-models/steps/alm.py"

if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("alm", CH23)
    alm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(alm)
    model, tok, _ = alm.load("units")
    silent = [SimpleNamespace(wave=np.zeros_like(u.wave)) for u in alm.TEST]
    for label, audio in (("the sentence", None), ("silence", alm.inputs("units", silent))):
        acc = alm.accuracy(model, tok, alm.TEST, audio)
        print(f"{label:<13}" + "  ".join(f"{k} {v:5.1f}%" for k, v in acc.items()))
    counts = Counter(len(u.words) for u in alm.TEST)
    print("word counts in the test set:", dict(sorted(counts.items())))
    a = alm.inputs("units", silent[:1])[0]
    print(f"silence of {alm.TEST[0].seconds:.2f} s is {len(a)} units;", "count reply:",
          alm.answer(model, tok, a, "how many words?"))
