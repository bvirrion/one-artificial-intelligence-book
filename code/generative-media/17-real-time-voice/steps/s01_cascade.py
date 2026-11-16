"""The cascade, one stage after the other: the user's question is recorded to the end, an
endpoint detector waits for 800 ms of silence, then the recogniser, the assistant, the
synthesiser and the vocoder each run in full. Process time of one thread, on a laptop."""

import rt

if __name__ == "__main__":
    rt.warm_up()
    wave, text, end = rt.turn(1)
    stop = rt.endpoint(wave, 800) * rt.FRAME
    heard, t_asr = rt.clock(rt.recognise, wave[: int(stop * 16000)])
    answer, t_llm = rt.clock(rt.reply, heard)
    said = rt.spoken_reply(answer, 5)
    mel, t_tts = rt.clock(rt.synthesize, said)
    sound, t_voc = rt.clock(rt.vocode, mel)
    print(f"user said '{text}' ({end:.2f} s); recogniser heard '{heard}'")
    print(f"assistant wrote {answer!r}; the synthesiser says '{said}'"
          f" ({len(sound) / 16000:.2f} s)")
    stages = [
        ("endpoint: wait for 800 ms of silence", stop - end),
        ("recogniser", t_asr),
        ("assistant", t_llm),
        ("synthesiser", t_tts),
        ("vocoder", t_voc),
    ]
    for name, seconds in stages:
        print(f"{name:<38} {seconds:6.3f} s")
    print(f"{'end of speech to first sound':<38} {sum(s for _, s in stages):6.3f} s")
