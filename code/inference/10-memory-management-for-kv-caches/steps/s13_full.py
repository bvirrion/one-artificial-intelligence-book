from collections import deque

from lab.trace import lengths

BT, POOL, T = 16, 4096, 2048  # blocks of 16 tokens; 256 MiB at BASE's shape; the model's block size
REQUESTS = lengths(2000, "chat", seed=1, block=T)


def blocks(tokens):
    return -(-tokens // BT)


def serve(reserve):
    """Every request waiting at the start; one decode step writes a token for every running request. reserve(prompt,
    output): the tokens a request is given at admission. A request that needs a block when none is free takes the
    newest request's blocks, and that one waits to be computed again from its prompt and the tokens it had written."""
    waiting, running, free = deque((p, o, False) for p, o in REQUESTS), [], POOL
    steps = in_flight = preempted = recomputed = 0
    while waiting or running:
        while waiting and blocks(reserve(*waiting[0][:2])) <= free:
            p, o, again = waiting.popleft()
            running.append([p, o, blocks(reserve(p, o))])  # tokens held, tokens still to write, blocks held
            free, recomputed = free - running[-1][2], recomputed + (p if again else 0)
        steps, in_flight = steps + 1, in_flight + len(running)
        for r in list(running):
            if r not in running:
                continue  # preempted earlier in this step
            if blocks(r[0] + 1) > r[2]:  # the next token needs a block
                if not free:
                    victim = running.pop()
                    free, preempted = free + victim[2], preempted + 1
                    waiting.appendleft((victim[0], victim[1], True))
                    if victim is r:
                        continue
                free, r[2] = free - 1, r[2] + 1
            r[0], r[1] = r[0] + 1, r[1] - 1
            if r[1] == 0:
                running.remove(r)
                free += r[2]
    return steps, in_flight / steps, preempted, recomputed


print("reservation at admission        steps   in flight   preempted   tokens recomputed")
for name, reserve in (("the whole block, 2048", lambda p, o: T), ("prompt + output, known", lambda p, o: p + o),
                      ("prompt only, then grow", lambda p, o: p + 1)):
    steps, in_flight, preempted, recomputed = serve(reserve)
    print(f"{name:26} {steps:9,} {in_flight:11.1f} {preempted:11,} {recomputed:19,}")
