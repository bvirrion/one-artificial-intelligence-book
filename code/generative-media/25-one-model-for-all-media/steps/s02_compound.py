"""Errors by stage. The recogniser is right on a question when the transcript gives the right
answer (its word count, its first word); the text model's accuracy on true transcripts; their
product against the cascade's measured accuracy on recognised transcripts."""
import numpy as np
from shared import accuracy, chapter_23, load, speech_test, transcripts

if __name__ == "__main__":
    truth, heard = transcripts()
    words = [u.words for u in chapter_23().TEST]
    pairs = list(zip(heard, truth, words, strict=True))
    stage1 = {"count": np.mean([len(h.split()) == len(w) for h, _, w in pairs]),
              "first word": np.mean([h.split()[:1] == t.split()[:1] for h, t, _ in pairs])}
    model, tok, _ = load("cascade")
    stage2 = accuracy(model, tok, speech_test(tok, truth))
    whole = accuracy(model, tok, speech_test(tok, heard))
    for kind, p1 in stage1.items():
        print(f"{kind:<11} recogniser {100 * p1:5.1f}%  x  text model {stage2[kind]:5.1f}%"
              f"  =  {p1 * stage2[kind]:5.1f}%   measured {whole[kind]:5.1f}%")
