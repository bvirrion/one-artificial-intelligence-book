import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import nar_model  # noqa: E402
from nar import PROMPT, N, mask_predict, repeats, sample_ar, score  # noqa: E402

scorer, tok = base_model("base")
scorer.eval()
corpus = load_corpus()
prompts, _ = batch(corpus.val, PROMPT, 64, torch.Generator().manual_seed(3))
real, _ = batch(corpus.val, PROMPT + N, 64, torch.Generator().manual_seed(4))
g = lambda: torch.Generator().manual_seed(5)  # noqa: E731
rows = [("real text", real[:, :PROMPT], real[:, PROMPT:]),
        ("base model, greedy", prompts, sample_ar(scorer, prompts, temperature=0.0)),
        ("base model, sampled", prompts, sample_ar(scorer, prompts, g=g())),
        ("32 passes, most likely", prompts, mask_predict(nar_model(), prompts, 32)),
        ("32 passes, sampled", prompts,
         mask_predict(nar_model(), prompts, 32, temperature=1.0, g=g()))]
print("64 continuations of 32 tokens   loss   repeats   distinct bigrams")
for name, before, cont in rows:
    same, distinct = repeats(cont)
    loss = score(scorer, before, cont).mean()
    print(f"  {name:28s} {loss:6.3f} {same:9.3f} {distinct:10.3f}")
print("greedy:", repr(tok.decode(rows[1][2][0].tolist())))
