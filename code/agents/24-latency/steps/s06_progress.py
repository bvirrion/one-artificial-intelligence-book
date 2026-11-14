from desk import MEDIAN, parallel, sequential
from turn import TOKENS, first_token, turn


def events(spans, stream, progress):
    """What the user sees, and from when: (seconds, what) in order."""
    answer = next(s for s in spans if s[0] == "answer")
    out = [(0.0, "a spinner")]
    if progress:
        out += [(start, f"Looking up: {name}") for name, kind, start, _ in spans
                if kind == "tool"]
        out.append((answer[2], "Writing the answer"))
    if stream:
        out.append((first_token(spans), f"the answer's first word, then {TOKENS - 1} more"))
    out.append((answer[3], "the whole answer"))
    return sorted(out)


DESIGNS = (("in sequence, shown when done", sequential, 0, 0),
           ("in parallel, shown when done", parallel, 0, 0),
           ("in parallel, streamed", parallel, 1, 0),
           ("in parallel, streamed, with progress", parallel, 1, 1))
for name, schedule, stream, progress in DESIGNS:
    seen = events(turn(MEDIAN, schedule), stream, progress)
    useful = next(t for t, what in seen if what != "a spinner")
    print(f"{name:37}: something at {useful:.2f} s, complete at {seen[-1][0]:.2f} s")
print("the last, event by event:")
for t, what in seen:
    print(f"  {t:5.2f} s  {what}")
