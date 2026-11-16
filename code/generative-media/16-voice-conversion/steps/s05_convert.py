"""Convert S2 to S5: S2's 30 sentences, the content encoder's bottleneck, and S5's centroid
in place of S2's embedding. Similarity to each speaker, the recogniser's WER, and one sound."""

import torch
import vc
from lab import audio, vocoder
from measure import centroid, convert, scores, sources


def rows(enc, model, source="S2", target="S5"):
    """(name, outputs): the source as it is, rebuilt, converted; the target saying the same
    sentences; and a cheat, the target saying its last sentence whatever the input."""
    src, tgt = sources(source), sources(target)
    s_emb, t_emb = centroid(enc, source), centroid(enc, target)
    return [
        (f"{source} as it is", src),
        (f"{source} rebuilt as {source}", [convert(model, f, s_emb) for f in src]),
        (f"{source} converted to {target}", [convert(model, f, t_emb) for f in src]),
        (f"{target} saying the same", tgt),
        (f"{target}, one other sentence", [tgt[-1]] * (len(src) - 1) + [tgt[0]]),
    ]


if __name__ == "__main__":
    enc, model = vc.speaker()[0], vc.converter(4)[0]
    s2, s5 = centroid(enc, "S2"), centroid(enc, "S5")
    print(f"centroids: cosine S2 to S5 {float(s2 @ s5):.3f}")
    print("                     similarity to S5   to S2    WER")
    out = rows(enc, model)
    for name, frames in out:
        to5, to2, wer = scores(enc, frames, s5, s2)
        print(f"{name:<22} {to5:12.3f}   {to2:8.3f}   {100 * wer:5.1f}%")
    voc = vocoder.vocoder("gan")[0]
    for name, f in (("source.wav", out[0][1][0]), ("converted.wav", out[2][1][0])):
        with torch.no_grad():
            wave = voc(torch.tensor(vc.to_logmel(f), dtype=torch.float32)[None])[0, 0].numpy()
        info = audio.write_wav(audio.sound_path("16-voice-conversion", name), wave)
        print(f"wrote {name}: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
