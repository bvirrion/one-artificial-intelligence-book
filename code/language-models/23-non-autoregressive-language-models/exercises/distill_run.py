"""distill_run.py STEM: exercise 8, the parallel decoder trained on for 500 more steps, once
on real text and once on the base model's own continuations, saved as STEM.json.

Both arms start from the main decoder (harness.nar_model) with a fresh AdamW at 1e-3 and the
same 16 training windows a step, corrupted by nar.corrupt with the same generator. The
distilled arm keeps each window's 16-token prompt and replaces its 32-token continuation by
one the base model samples at temperature 0.7, all 8,000 written before training. Each arm
then writes 64 continuations of s08's prompts in 8 and in 32 passes, sampled, scored as s08
scores them: the base model's loss and the share of distinct bigrams.
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.runcache import atomic_json, cache_dir

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import nar_model  # noqa: E402
from nar import IGNORE, PROMPT, N, corrupt, mask_predict, repeats, sample_ar, score  # noqa: E402

STEPS, B, TEACHER_T = 500, 16, 0.7
stem = sys.argv[1]
corpus = load_corpus()
scorer = base_model("base")[0].eval()
start = time.perf_counter()
g = torch.Generator().manual_seed(7)
windows = torch.cat([batch(corpus.train, PROMPT + N, B, g)[0] for _ in range(STEPS)])
teacher = torch.Generator().manual_seed(8)
taught = torch.cat([sample_ar(scorer, windows[i:i + 64, :PROMPT], TEACHER_T, teacher)
                    for i in range(0, len(windows), 64)])
distilled = torch.cat([windows[:, :PROMPT], taught], 1)
written = time.perf_counter() - start
prompts, _ = batch(corpus.val, PROMPT, 64, torch.Generator().manual_seed(3))
record = {"steps": STEPS, "teacher_temperature": TEACHER_T, "teacher_seconds": written}
for arm, data in (("real", windows), ("distilled", distilled)):
    model = nar_model().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g, curve = torch.Generator().manual_seed(2), []
    for step in range(STEPS):
        inputs, labels, _ = corrupt(data[step * B:(step + 1) * B], g)
        logits = model(inputs).flatten(0, 1)
        loss = F.cross_entropy(logits, labels.flatten(), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(loss.item())
    model.eval()
    for passes in (8, 32):
        cont = mask_predict(model, prompts, passes, temperature=1.0,
                            g=torch.Generator().manual_seed(5))
        record[f"{arm}_{passes}"] = [score(scorer, prompts, cont).mean().item(),
                                     repeats(cont)[1]]
    record[f"{arm}_loss_last100"] = sum(curve[-100:]) / 100
record["seconds"] = time.perf_counter() - start
atomic_json(record, (cache_dir() / stem).with_suffix(".json"))
