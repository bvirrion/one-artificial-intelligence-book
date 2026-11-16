"""A target known only from about 10 seconds: S6, never in the converter's training, one
centroid from its first utterances until they pass 10 s. S2's sentences converted to it
(width 4)."""

import torch
import vc
from lab import speech
from measure import centroid, convert, embed, scores, sources

if __name__ == "__main__":
    enc, model = vc.speaker()[0], vc.converter(4)[0]
    us, i = [], 0
    while sum(u.seconds for u in us) < 10:
        us.append(speech.utterance(50_000 + i, "S6"))
        i += 1
    s6 = torch.nn.functional.normalize(sum(embed(enc, vc.mel(u)) for u in us), dim=0)
    print(f"S6 from {len(us)} utterances, {sum(u.seconds for u in us):.1f} s")
    s2 = centroid(enc, "S2")
    for name, frames in (
        ("S6 saying the sentences", sources("S6")),
        ("S2 converted to S6", [convert(model, f, s6) for f in sources("S2")]),
    ):
        to6, to2, wer = scores(enc, frames, s6, s2)
        print(f"{name:<24} similarity to S6 {to6:.3f}, to S2 {to2:.3f}, WER {100 * wer:.1f}%")
