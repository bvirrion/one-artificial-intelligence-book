"""The whole budget on 200 turns, one in four with a 600-ms pause after the second word: the
delay from the end of the user's speech to the system's first sound, cascade against
streaming, its median and 95th percentile, and the stage that dominates it. Streaming reads
the speech in 160-ms chunks with 320 ms of lookahead while the user talks, so only the last
chunk is left at the endpoint; then the first 4 tokens, one word of speech, 40 frames of
vocoder."""

import numpy as np
import rt


def delays(i, silence, streaming):
    """[(stage, seconds)] of one turn, and whether the endpoint cut the user off."""
    wave, _, end = rt.turn(900 + i, ("S1", "S3")[i % 2], 600 * (i % 4 == 0), (3, 6))
    stop = rt.endpoint(wave, silence) * rt.FRAME
    heard = wave[: int(stop * 16000)]
    if streaming:
        last = heard[-(16 + 100 + 32) * 160 :]
        _, t_asr = rt.clock(rt.recognise, last)  # one pass: past, last chunk, lookahead
        question = rt.recognise(heard, 16, 100, 32)
        _, t_llm = rt.clock(rt.reply, question, 4)
        word = rt.spoken_reply(rt.reply(question), i).split()[0] + "."
        mel, t_tts = rt.clock(rt.synthesize, word)
        _, t_voc = rt.clock(rt.vocode, mel[:, :40])
    else:
        question, t_asr = rt.clock(rt.recognise, heard)
        answer, t_llm = rt.clock(rt.reply, question)
        mel, t_tts = rt.clock(rt.synthesize, rt.spoken_reply(answer, i))
        _, t_voc = rt.clock(rt.vocode, mel)
    stages = [("endpoint", max(stop - end, 0)), ("recogniser", t_asr), ("assistant", t_llm),
              ("synthesiser", t_tts), ("vocoder", t_voc)]
    return stages, stop < end


if __name__ == "__main__":
    rt.warm_up()
    print("pipeline          median s   p95 s   cut off   endpoint share   slowest compute")
    for name, silence, streaming in (("cascade, 800", 800, False),
                                     ("streaming, 800", 800, True),
                                     ("streaming, 500", 500, True)):
        runs = [delays(i, silence, streaming) for i in range(200)]
        t = np.array([[s for _, s in r] for r, _ in runs])
        total = t.sum(1)
        share = 100 * t[:, 0].sum() / total.sum()
        compute = runs[0][0][1 + int(np.argmax(t[:, 1:].mean(0)))][0]
        cut = sum(c for _, c in runs)
        print(f"{name:<16} {np.median(total):9.3f}   {np.percentile(total, 95):5.3f}"
              f"   {cut:3d}/200   {share:13.1f}%   {compute}")
