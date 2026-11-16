"""Position in music: learned absolute positions against rotary ones, trained alike on 128
tokens. Each model writes 288 tokens, tune after tune; the absolute one can only look at its
last 128 tokens, the rotary one sees everything, or, as "rotary/128", its last 128 too. The
tests on tunes that start before token 128 and on tunes that start after it."""

import gen
import lms
import music
import music_checks as checks
import torch


def stream(model, seed, length=288, context=None):
    """Tunes back to back: after each END comes a new START."""
    g = torch.Generator().manual_seed(seed)
    ids = [music.BOS]
    with torch.no_grad():
        while len(ids) < length:
            logits = model(torch.tensor([ids[-(context or len(ids)) :]]))[0, -1]
            ids.append(int(torch.multinomial(logits.softmax(-1), 1, generator=g)))
            if ids[-1] == music.EOS:
                ids.append(music.BOS)
    return ids


def split(ids):
    """[(start index, notes or None)] of each complete tune in a stream."""
    out, start = [], 0
    for i, t in enumerate(ids):
        if t == music.EOS:
            out.append((start, music.notes_of(ids[start : i + 1])))
        if t == music.BOS:
            start = i
    return out


if __name__ == "__main__":
    print("positions    tunes from    tunes   key     beat    cadence   all three")
    for name, context in (("absolute", 128), ("rotary", None), ("rotary/128", 128)):
        model = lms.lm("events" if name == "absolute" else "rotary")[0]
        streams = [stream(model, 2000 + seed, context=context) for seed in range(20)]
        tunes = [t for ids in streams for t in split(ids)]
        for label, keep in (("0-127", lambda s: s < 128), ("128-287", lambda s: s >= 128)):
            part = [checks.tests(n) if n else (False,) * 3 for s, n in tunes if keep(s)]
            r = gen.rates(part)
            print(f"{name:<10}   {label:<10}  {len(part):5d}   {r[0]:5.1f}%  {r[1]:5.1f}%"
                  f"  {r[2]:6.1f}%   {r[3]:6.1f}%")
