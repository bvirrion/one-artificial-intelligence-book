"""An open-loop load generator for Book 10 ch. 16: a trace replayed against a serving engine by the wall clock.

    records = replay(trace, "127.0.0.1", 30161)          # one lab.servesim.Record per request, in trace order

Each request is sent at its arrival time, whatever the engine is doing, on its own TCP connection, as one line:
"tenant output t1 ... tn" (the prompt's ids from lab.trace.prompt_tokens). The engine answers one token per line,
then "end"; or "rejected" or "error" at once. Times are seconds from the start of the replay, on the monotonic clock
that the worker and the router also read. A Record's start is when its request was really sent: start - arrival is
the generator's own lateness, which an open-loop test must keep small. first, times and done are when the lines were
read. A refused request has no times and its done is the moment of the refusal; tokens are the ids received. With a
worker started with --stamps, stamps holds when the worker sent each token, on the same scale: perf_counter and the
worker's steady_clock both read CLOCK_MONOTONIC on Linux.

One process and one thread: a selector waits for whichever comes first, the next arrival or a line from any open
connection. closed=True is the mistake of chapter 16's mutants: each request waits until the previous has finished.
A replay still running after timeout seconds stops, and marks every request it has not finished refused="timeout".
Chapter 17 restarts engines under load: a request that cannot connect is refused="unreachable", and one whose
connection closes before its "end" is refused="cut", with the tokens it got.

Chapter 18 adds clients that give up and try again: with give_up=g, an attempt with no "end" g seconds after it
was sent is closed by the client; a closed, rejected or failed attempt is sent again after backoff(k) seconds
(k = 1 for the first retry), up to retries more times, and then the request is refused="gave up" (or keeps its
last refusal). The engine is not told: an attempt the client closed may still be computed. A Record's attempts
counts the attempts sent; its first, times and tokens are those of the last one.
"""
import heapq
import selectors
import socket
import time

from lab.servesim import Record
from lab.trace import prompt_tokens


def replay(trace, host, port, *, tokens=prompt_tokens, closed=False, timeout=600.0, give_up=None, retries=0,
           backoff=None) -> list:
    """Send every request of the trace at its arrival time and read its answer; stop after timeout s.
    port is a number, or a function of the request's index that returns one, asked when the request is sent.
    give_up, retries, backoff: clients that abandon an attempt after give_up s and try again (see above)."""
    records = [Record(i, r.t, prompt=r.prompt, output=r.output, tenant=r.tenant) for i, r in enumerate(trace)]
    for rec in records:
        rec.refused, rec.stamps, rec.attempts = None, [], 0  # "rejected" or "error" if refused; send times
    order = sorted(range(len(trace)), key=lambda i: trace[i].t)
    lines = [f"{trace[i].tenant} {trace[i].output} {' '.join(map(str, tokens(trace[i])))}\n".encode()
             for i in range(len(trace))]
    sel, partial, nxt, start = selectors.DefaultSelector(), {}, 0, time.perf_counter()
    again, opened, conns = [], {}, {}  # retries due as (time, index); each open attempt's send time and socket

    def failed(i, why, now):  # an attempt ended without "end": try again, or keep the refusal
        rec = records[i]
        if rec.attempts <= retries:
            heapq.heappush(again, (now + (backoff(rec.attempts) if backoff else 0.0), i))
        else:
            rec.refused, rec.done = why, now

    def send(i):
        rec = records[i]
        rec.attempts += 1
        if rec.attempts > 1:  # a retry: what the last attempt got is dropped
            rec.tokens, rec.times, rec.stamps, rec.first, rec.refused = [], [], [], Record(0, 0).first, None
        try:
            conn = socket.create_connection((host, port(i) if callable(port) else port))
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.sendall(lines[i])
        except OSError:  # nothing listens there: the request is lost before it starts
            now = time.perf_counter() - start
            rec.start = rec.start if rec.attempts > 1 else now
            rec.done = now
            failed(i, "unreachable", now)
            return
        now = time.perf_counter() - start
        if rec.attempts == 1:
            rec.start = now
        rec.done = Record(0, 0).done if rec.attempts > 1 else rec.done
        conn.setblocking(False)
        sel.register(conn, selectors.EVENT_READ, i)
        partial[i], opened[i], conns[i] = b"", now, conn

    while nxt < len(order) or sel.get_map() or again:
        now = time.perf_counter() - start
        if now > timeout:  # give up: whatever is still open, or not yet sent, is marked and returned
            for key in list(sel.get_map().values()):
                records[key.data].refused = "timeout"
                sel.unregister(key.fileobj)
                key.fileobj.close()
            for i in order[nxt:] + [i for _, i in again]:
                records[i].refused = "timeout"
            break
        while nxt < len(order) and trace[order[nxt]].t <= now and not (closed and sel.get_map()):
            send(order[nxt])
            nxt += 1
        while again and again[0][0] <= now:
            send(heapq.heappop(again)[1])
        if give_up is not None:
            for i in [i for i, t in opened.items() if now - t > give_up]:
                sel.unregister(conns[i])
                conns.pop(i).close()
                del opened[i]
                failed(i, "gave up", now)
        wait = max(0.0, trace[order[nxt]].t - now) if nxt < len(order) and not closed else 0.05
        if again:
            wait = min(wait, max(0.0, again[0][0] - now))
        if give_up is not None and opened:
            wait = min(wait, max(0.0, min(opened.values()) + give_up - now))
        for key, _ in sel.select(timeout=wait):
            i, rec = key.data, records[key.data]
            try:
                data = key.fileobj.recv(1 << 16)
            except OSError:  # the server went away mid-answer
                data = b""
            stamp = time.perf_counter() - start
            *done, partial[i] = (partial[i] + data).split(b"\n")
            for word in (w.decode() for w in done):
                if word in ("end", "rejected", "error"):
                    rec.done, rec.refused = stamp, None if word == "end" else word
                else:
                    token, *sent = word.split()  # a worker started with --stamps adds when it sent the token
                    rec.tokens.append(int(token))
                    rec.stamps += [float(t) - start for t in sent]
                    rec.times.append(stamp)
                    rec.first = rec.first or stamp
            if not data or rec.done:
                if not rec.done:  # closed before "end": the answer was cut
                    rec.refused = "cut"
                rec.done = rec.done or stamp
                sel.unregister(key.fileobj)
                key.fileobj.close()
                opened.pop(i, None), conns.pop(i, None)
                if rec.refused and retries:  # a refusal, an error or a cut: the client tries again
                    why, rec.done = rec.refused, Record(0, 0).done
                    failed(i, why, stamp)
    return records
