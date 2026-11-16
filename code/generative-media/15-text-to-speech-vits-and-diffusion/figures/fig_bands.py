"""Chart data: the fine detail of each band of the log-mel frames, real, from chapter 14's
duration model and from the three decoders, averaged over the 30 sentences of s03."""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import audio, tts  # noqa: E402
from s03_variance_back import generate  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
real = tts.corpus(30, seed=70, n_words=(4, 4))
base = tts.tts("duration")[0]
diff, flow, vits = (tts.tts15(name)[0] for name in ("diffusion", "flow", "vits"))
mels = {"real": [audio.log_mel(u.wave) for u in real]}
outs = {"duration": [], "diffusion": [], "flow": [], "vits": []}
with torch.no_grad():
    for u in real:
        cond = base.synthesize(torch.tensor(tts.tokens(u.text)))[0]
        outs["duration"].append(cond)
        outs["diffusion"].append(generate(diff, "diffusion", cond, 25, 0.6))
        outs["flow"].append(generate(flow, "flow", cond, 25))
        outs["vits"].append(vits.synthesize(tts.tokens(u.text))[0])
for name, fs in outs.items():
    mels[name] = [tts.denormalise(np.asarray(f)) for f in fs]
with open(OUT / "band_detail.csv", "w", encoding="utf8") as f:
    f.write("band," + ",".join(mels) + "\n")
    per = {
        name: np.mean(
            [np.var(m[:, 1:-1] - 0.5 * (m[:, :-2] + m[:, 2:]), axis=1) for m in ms], 0
        )
        for name, ms in mels.items()
    }
    for b in range(40):
        f.write(f"{b + 1}," + ",".join(f"{per[name][b]:.3f}" for name in mels) + "\n")
print({name: round(float(np.mean(per[name])), 3) for name in mels})
