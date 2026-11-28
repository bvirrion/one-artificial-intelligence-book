def continuous(requests, max_batch, kv_capacity):
    """requests: (arrival step, prompt tokens, output tokens), in arrival order.
    Each step, every running request decodes one token, and waiting requests
    join, first come first served, while a slot is free and their whole KV
    reservation (prompt + output) fits; a request's prefill step produces its
    first token. A finished request frees its slot and memory at once.
    Returns each request's finish step (the number of steps elapsed)."""
    finish, running, waiting = [None] * len(requests), {}, list(range(len(requests)))
    reserved, step = 0, 0
    if any(p + o > kv_capacity for _, p, o in requests):
        raise ValueError("a request can never fit")
    while waiting or running:
        while waiting and requests[waiting[0]][0] <= step and len(running) < max_batch:
            i = waiting[0]
            _, p, o = requests[i]
            if reserved + p + o > kv_capacity:
                break  # head of line waits for memory; no overtaking
            waiting.pop(0)
            reserved += p + o
            running[i] = o  # tokens still to emit; the prefill step emits the first
        for i in list(running):
            running[i] -= 1
            if running[i] == 0:
                del running[i]
                reserved -= requests[i][1] + requests[i][2]
                finish[i] = step + 1
        step += 1
    return finish
