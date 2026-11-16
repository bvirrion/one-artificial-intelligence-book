"""Streaming synthesis: speak the first word as soon as the assistant has written it, while it
writes the rest. Time from the recognised question to the first sound, on 20 questions: the
whole reply first, against the first word only (4 tokens of the assistant, one word of
speech, the vocoder on its first 32 frames)."""

import numpy as np
import rt
from s03_streaming_asr import TURNS


def whole(question, seed):
    answer, t_llm = rt.clock(rt.reply, question)
    mel, t_tts = rt.clock(rt.synthesize, rt.spoken_reply(answer, seed))
    _, t_voc = rt.clock(rt.vocode, mel)
    return t_llm + t_tts + t_voc, mel.shape[1] * rt.FRAME


def first_word(question, seed):
    answer, t_llm = rt.clock(rt.reply, question, 4)
    word = rt.spoken_reply(rt.reply(question), seed).split()[0] + "."
    mel, t_tts = rt.clock(rt.synthesize, word)
    _, t_voc = rt.clock(rt.vocode, mel[:, :32])
    return t_llm + t_tts + t_voc, answer


if __name__ == "__main__":
    rt.warm_up()
    questions = [text for _, text, _ in TURNS[:20]]
    full = [whole(q, i) for i, q in enumerate(questions)]
    first = [first_word(q, i) for i, q in enumerate(questions)]
    print(f"whole reply, then speak: {np.mean([t for t, _ in full]):.4f} s to first sound"
          f" (replies of {np.mean([d for _, d in full]):.2f} s of speech)")
    print(f"first word, then speak:  {np.mean([t for t, _ in first]):.4f} s to first sound")
    print(f"the assistant's first 4 tokens, e.g. {first[0][1]!r}, {first[1][1]!r}")
