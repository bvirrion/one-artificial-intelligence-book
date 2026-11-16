"""The run: 1,500 steps on 1,500 utterances of five speakers, the frame and duration losses of
chapter 14, logged every 100 steps; trained once in a child process and cached."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab import tts
from lab.stepruns import trained

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the cached run starts elsewhere
import s03_model as m  # noqa: E402


def train(name, steps=1500, size=16):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    data, model = m.examples(), m.MultiSpeakerTTS()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    log, recent, start = [], [], time.time()
    for step in range(1, steps + 1):
        pick = [data[i] for i in rng.integers(0, len(data), size)]
        b, who = tts.collate(pick), torch.tensor([e["speaker"] for e in pick])
        out, log_dur = model(b["tokens"], b["n_tok"], b["dur"], who)
        t = min(out.shape[1], b["mel"].shape[1])
        frames = (torch.arange(t)[None] < b["n_mel"][:, None]).float()[..., None]
        toks = (torch.arange(b["tokens"].shape[1])[None] < b["n_tok"][:, None]).float()
        loss = ((out[:, :t] - b["mel"][:, :t]) ** 2 * frames).sum() / (frames.sum() * 40)
        dur = ((log_dur - torch.log1p(b["dur"].float())) ** 2 * toks).sum() / toks.sum()
        opt.zero_grad()
        (loss + dur).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        recent.append([float(loss.detach()), float(dur.detach())])
        if step % 100 == 0:
            log.append([step, *np.mean(recent, 0).tolist()])
            recent = []
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start}


# The training runs
def load():
    run = trained(__file__, "tts19")
    model = m.MultiSpeakerTTS()
    model.load_state_dict(run["state"])
    return model.eval(), run


if __name__ == "__main__":
    model, run = load()
    print("step   frame loss   duration loss")
    for step, frame, dur in run["log"][1::4]:
        print(f"{step:4d}   {frame:10.3f}   {dur:13.3f}")
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters,"
          f" trained in {run['seconds'] / 60:.1f} min on one thread")
