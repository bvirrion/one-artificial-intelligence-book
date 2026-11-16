"""Does the voice change the answer? 60 new sentences, each spoken by the five training speakers
and by S6, a voice never heard in training (sets that stay within 2.5 s): the share of answers
that are the same in all five training voices, and the accuracy in each voice."""
import numpy as np
from alm import WORDS, answer, inputs, load, spoken_questions
from lab import speech

VOICES = speech.TRAIN_SPEAKERS + (speech.HELD_OUT_SPEAKER,)

if __name__ == "__main__":
    sets, seed = [], 23_500
    while len(sets) < 60:
        utts = [speech.utterance(seed, s, WORDS) for s in VOICES]
        seed += 1
        if max(u.seconds for u in utts) <= 2.5:
            sets.append(utts)
    for kind in ("units", "codec"):
        model, tok, _ = load(kind)
        replies = np.empty((60, 6, 3), dtype=object)
        right = np.zeros((60, 6, 3))
        for i, utts in enumerate(sets):
            for v, (u, a) in enumerate(zip(utts, inputs(kind, utts), strict=True)):
                for j, (q, truth) in enumerate(spoken_questions(u)):
                    replies[i, v, j] = answer(model, tok, a, q)
                    right[i, v, j] = replies[i, v, j] == truth
        same = [100 * np.mean([len(set(replies[i, :5, j])) == 1 for i in range(60)])
                for j in range(3)]
        print(f"{kind:<6} same in the 5 training voices: count {same[0]:5.1f}%, question"
              f" {same[1]:5.1f}%, first word {same[2]:5.1f}%")
        for name, j in (("count", 0), ("first word", 2)):
            print(f"       {name:<11} right: " + "  ".join(
                f"{s.name} {100 * right[:, v, j].mean():5.1f}%" for v, s in enumerate(VOICES)))
