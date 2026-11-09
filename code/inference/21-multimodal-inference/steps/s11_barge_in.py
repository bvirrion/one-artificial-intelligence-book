FRAME, SPEED, DETECT = 0.020, 3.0, 0.200  # s a frame; 3 x real time; detecting the voice, s


def barge_in(ahead, lag, flush):
    """A voice reply runs `ahead` frames in front of the speaker, in the client's buffer. The
    user starts talking: after DETECT seconds the client stops playing, flushing its buffer or
    not, and sends a cancel that reaches the generator `lag` frames of generation later
    (chapter 19). Returns the frames generated and never played, their compute in seconds, and
    how long the user hears the reply over their own voice."""
    wasted = ahead + lag  # the buffer, and what the generator writes before it hears
    heard = DETECT + (0.0 if flush else ahead * FRAME)
    return wasted, wasted * FRAME / SPEED, heard


if __name__ == "__main__":
    print("frames ahead  cancel lag  frames wasted  compute (s)  heard, flushed  not flushed")
    for ahead in (5, 25, 150):
        for lag in (1, 10):
            wasted, compute, flushed = barge_in(ahead, lag, True)
            heard = barge_in(ahead, lag, False)[2]
            print(f"{ahead:12} {lag:11} {wasted:14} {compute:12.2f} {flushed:13.2f} s"
                  f" {heard:10.2f} s")
