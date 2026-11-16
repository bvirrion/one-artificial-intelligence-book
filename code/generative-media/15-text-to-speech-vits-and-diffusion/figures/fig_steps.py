"""Chart data: fine detail (of real) and the recogniser's WER against the number of sampling
steps, for the diffusion decoder (DDIM) and the flow-matching decoder (Euler), on the 30
sentences of s03."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import asr, tts  # noqa: E402
from s03_variance_back import evaluate, generate, real_detail  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
ctc, base = asr.asr("ctc")[0], tts.tts("duration")[0]
models = {kind: tts.tts15(kind)[0] for kind in ("diffusion", "flow")}
v_real = real_detail()
with torch.no_grad():
    conds = {}
    cond = lambda t: conds.setdefault(  # noqa: E731
        t, base.synthesize(torch.tensor(tts.tokens(t)))[0])
    with open(OUT / "steps.csv", "w", encoding="utf8") as f:
        f.write("steps,diffusion_detail,diffusion_wer,flow_detail,flow_wer\n")
        for steps in (4, 10, 25, 100):
            row = []
            for kind, model in models.items():
                v, wer, _ = evaluate(
                    lambda t, m=model, k=kind, s=steps: generate(m, k, cond(t), s), ctc)
                row += [v / v_real, 100 * wer]
            f.write(f"{steps}," + ",".join(f"{x:.2f}" for x in row) + "\n")
            print(steps, [round(x, 2) for x in row])
