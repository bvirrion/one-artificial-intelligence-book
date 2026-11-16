"""The design table: five acoustic models on the same 30 sentences, the diffusion decoder at
temperature 0.6, between the best two of s06. Fine detail against real speech, the WER,
seconds of one thread a second of speech, training minutes."""

import torch
from lab import asr, tts
from s03_variance_back import evaluate, generate, real_detail

if __name__ == "__main__":
    ctc, base = asr.asr("ctc")[0], tts.tts("duration")
    diff, flow, vits = tts.tts15("diffusion"), tts.tts15("flow"), tts.tts15("vits")
    cond = lambda t: base[0].synthesize(torch.tensor(tts.tokens(t)))[0]  # noqa: E731
    designs = {
        "duration (ch. 14)": (cond, base[1]["seconds"]),
        "+ diffusion, 25, T 0.6": (
            lambda t: generate(diff[0], "diffusion", cond(t), 25, 0.6),
            base[1]["seconds"] + diff[1]["seconds"],
        ),
        "+ flow, 10 steps": (
            lambda t: generate(flow[0], "flow", cond(t), 10),
            base[1]["seconds"] + flow[1]["seconds"],
        ),
        "+ flow, 25 steps": (
            lambda t: generate(flow[0], "flow", cond(t), 25),
            base[1]["seconds"] + flow[1]["seconds"],
        ),
        "VITS-like": (lambda t: vits[0].synthesize(tts.tokens(t))[0], vits[1]["seconds"]),
    }
    v_real = real_detail()
    print("design                  detail of real   WER     s a second   training min")
    for name, (make, seconds) in designs.items():
        v, wer, rtf = evaluate(make, ctc)
        print(
            f"{name:<22}  {v / v_real:16.2f}   {100 * wer:5.1f}%   {rtf:10.3f}"
            f"   {seconds / 60:12.1f}"
        )
