"""Exercise 4: the diffusion decoder at 25 DDIM steps with eta 0, 0.5 and 1 (fresh noise at
every step), on the sentences of s03: fine detail against real speech and the WER."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lab import asr, diffusion, tts  # noqa: E402
from s01_condition import detail  # noqa: E402
from s03_variance_back import SCHEDULE, TEXTS, real_detail, recognise  # noqa: E402

if __name__ == "__main__":
    ctc, base = asr.asr("ctc")[0], tts.tts("duration")[0]
    denoiser, base_detail = tts.tts15("diffusion")[0], real_detail()
    conds = [base.synthesize(torch.tensor(tts.tokens(t)))[0] for t in TEXTS]
    print("eta    detail (of real)   WER")
    for eta in (0.0, 0.5, 1.0):
        g = torch.Generator().manual_seed(0)
        outs = [
            diffusion.ddim_sample(denoiser, SCHEDULE, (1, *c.shape), g, 25, eta, cond=c[None])[
                0
            ]
            for c in conds
        ]
        d = np.mean([detail(f) for f in outs])
        wer = asr.wer(TEXTS, [recognise(ctc, f) for f in outs])
        print(f"{eta:3.1f}   {d:6.3f} ({d / base_detail:.2f})   {100 * wer:5.1f}%")
