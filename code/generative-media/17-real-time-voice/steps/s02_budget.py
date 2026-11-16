"""The budget of a turn: the cascade of s01 on 20 questions, each stage's mean time and share
of the delay from the end of the user's speech to the system's first sound."""

import numpy as np
import rt


def cascade(seed, speaker="S1", silence=800):
    """One turn through the cascade: [(stage, seconds)] from the end of the user's speech."""
    wave, _, end = rt.turn(seed, speaker)
    stop = rt.endpoint(wave, silence) * rt.FRAME
    heard, t_asr = rt.clock(rt.recognise, wave[: int(stop * 16000)])
    answer, t_llm = rt.clock(rt.reply, heard)
    mel, t_tts = rt.clock(rt.synthesize, rt.spoken_reply(answer, seed))
    _, t_voc = rt.clock(rt.vocode, mel)
    return [("endpoint", stop - end), ("recogniser", t_asr), ("assistant", t_llm),
            ("synthesiser", t_tts), ("vocoder", t_voc)]


if __name__ == "__main__":
    rt.warm_up()
    turns = [cascade(300 + i, ("S1", "S3")[i % 2]) for i in range(20)]
    times = np.array([[s for _, s in t] for t in turns])
    total = times.sum(1)
    print("stage          mean s    share")
    for k, (name, _) in enumerate(turns[0]):
        share = 100 * times[:, k].sum() / total.sum()
        print(f"{name:<12} {times[:, k].mean():8.3f}   {share:5.1f}%")
    print(f"{'total':<12} {total.mean():8.3f}   slowest turn {total.max():.3f} s")
    print(f"compute alone, without the endpoint wait: {times[:, 1:].sum(1).mean():.3f} s")
