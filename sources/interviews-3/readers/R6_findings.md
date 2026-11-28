# R6 findings (chapter 7, distributed-and-systems-coding)
Read: 40 of 40 questions, in the shuffled order.

Chapter tests: `OMP_NUM_THREADS=1 systemd-run ... pytest -q tests` gives 42 passed in 70.7 s. Every probe named below is in
my scratch directory and was run under `.venv/bin/python -I` or g++ 11.4.

## iq:iv3:distributed-and-systems-coding:20  [severity: wrong]
Where: answer paragraphs 1 and 2
Claim: "every served request finishes within 6.0 s ... only 26 of its 200 requests finish within 6 s" and "the requests it accepts are served in time"
Problem: the stem sets the deadline at 5 s and asks for the "number of requests served on time". The answer moves the
bar to 6 s for both queues. That hides the fact that the admission queue, as written, serves almost every request
late. I reran the test's own simulation (`p20.py`). Admission: 250 arrivals, 200 served, 45 refused, 5 still queued.
Only **21 of the 200 finish within 5 s**, and the median latency is 5.6 s. The unbounded queue also has **21** within
5 s. Measured against the stated deadline, the two policies serve the same number on time. Being off by one service
time is not harmless here, as paragraph 3 says it is: in steady overload the queue stays at the threshold, so nearly
every admitted request misses by up to 1 s.
Fix: count the time left on the request in service:
`est = max(0, busy_until - now) + (len(queue) + 1) * service`. My probe (`p20b.py`) gives 200 served, 46 refused,
**all 200 within 5 s**, worst latency 5.0 s and median 4.6 s. Report the counts against 5 s for both queues
(200 against 21). Drop "6 and not 5", or say plainly that the simple estimate misses the deadline for most requests.

## iq:iv3:distributed-and-systems-coding:39  [severity: wrong]
Where: answer paragraph 3
Claim: "the finally cancels the producer, which raises CancelledError inside the generator at its current await. The generator's own finally then runs ... Awaiting the cancelled task ... makes sure the cleanup has finished before stream returns."
Problem: with a slow client the queue is full. The producer task is then suspended in `await q.put(token)`, inside
`produce()`, not inside the generator. Cancelling the task ends the `async for` with an exception, but it does not
close the async generator. The generator's `finally` runs only later, when the loop's asyncgen finalizer calls
`aclose()`, or at `asyncio.run` shutdown. Probe `p39.py`: the client sleeps 10 ms per token and leaves after 5. The
generator's `finally` had not run when `stream` returned (False), and it had run two loop ticks later (True). This
holds whether or not the generator awaits inside. In a server that keeps running, "frees the request's slot and cache"
therefore happens after `stream` returns, at a time nobody controls. The test cannot see this: it reads `finished`
only after `asyncio.run()` returns, and `shutdown_asyncgens` has closed the generator by then.
Fix: in `produce`, open the generator with `async with contextlib.aclosing(generate()) as agen: async for token in agen:`
(Python 3.10 has it). Have the test check `finished` inside `main()`, right after `stream` returns, with a client
slow enough that the queue fills.

## iq:iv3:distributed-and-systems-coding:21  [severity: misleading]
Where: answer paragraph 3
Claim: "The model must also return exactly one output per input, which the strict=True on the zip enforces: a model that drops a row raises instead of shifting every later result to the wrong caller."
Problem: the `zip(..., strict=True)` is outside the `try`. The `ValueError` it raises therefore kills the batcher
thread. The futures before the short point are already resolved, the rest of the batch never is, and every later
`submit` hangs for ever. Probe `p21.py`, with a model that returns one row too few on a batch of 4: futures done
`[True, True, True, False]`, `thread.is_alive()` False, and a new request times out. This is the
"one bad batch stops the server" outcome that paragraph 1 says the design avoids.
Fix: inside the `try`, check `len(ys) == len(batch)` and raise there, so that every future of the batch gets the error
and the loop goes on. Or catch around the hand-out and fail the remaining futures. Say that this is what
`strict=True` alone does not give.

## iq:iv3:distributed-and-systems-coding:18  [severity: misleading]
Where: answer paragraph 1 (and the listing's order of checks)
Claim: "A frame that is complete but has a wrong marker or checksum is real damage: the reader raises a ValueError"
Problem: the reader trusts the length field before it checks the marker. A damaged length (or a damaged marker whose
length bytes happen to be large) makes a complete frame look "not yet written". The reader then stops silently at the
same offset on every call, for ever. Probe `p18.py` flips the high byte of frame 5's length in a finished 10-frame
file. `read_from(path, 0)` returns 5 payloads and no error. So the claim that damage and a partial tail are told apart
holds only for damage to the payload or the CRC.
Fix: check the marker as soon as the 12-byte header is read, before reading the payload. Bound `n` by a maximum record
size, so that an impossible length is reported as damage. Say that a corrupted length cannot be told from a partial
write until the writer has appended past it.

## iq:iv3:distributed-and-systems-coding:27  [severity: incomplete]
Where: answer paragraphs 1 and 3
Claim: "Balancing by samples matters because the step is as slow as the slowest rank, and a worker that runs out of files early leaves its rank waiting on the others."
Problem: the assignment balances (rank, worker) slots, not ranks, and the ranks end up with different sample counts.
From the answer's own loads `[50, 44, 45, 43, 44, 40]`, rank 0 gets 94 samples, rank 1 gets 88 and rank 2 gets 84. In
data parallelism, unequal counts mean unequal step counts, so the rank with most data waits for ever in its last
all-reduce. That is the failure Q3 warns about. The real consequence is that hang, not slowness, and the answer leaves
it out.
Fix: add that the ranks must still run the same number of steps. Truncate each rank to the minimum count, pad with
weight-0 rows as in Q4, or stop all ranks on an all-reduced "anyone exhausted" flag.

## iq:iv3:distributed-and-systems-coding:7  [severity: minor]
Where: answer paragraph 1
Claim: "At byte 1 the address is misaligned for both types, which is undefined behaviour, and the float load also breaks strict aliasing."
Problem: the `uint32_t` load breaks strict aliasing too. The buffer's objects are `unsigned char`, and reading them
through a `uint32_t` lvalue is just as much an aliasing violation as reading them through a `float` one. Only char
types may alias anything.
Fix: "...and both loads break strict aliasing: neither uint32_t nor float may be used to read an unsigned char array."

## iq:iv3:distributed-and-systems-coding:12  [severity: minor]
Where: answer paragraph 2
Claim: "so a state saved at an epoch boundary reads as the next epoch, batch 0"
Problem: the generator is suspended at the `yield` of the last batch, before the rollover line runs. After 6 batches
(one full epoch) `state()` returns `{'epoch': 0, 'next_batch': 6}` (probe). That is equivalent on resume, because the
inner `while` fails at once and the epoch rolls over, but it is not what the sentence says.
Fix: "a state saved after the last batch of an epoch reads (epoch, number of batches); on resume the inner loop is
skipped and the epoch rolls over, so it resumes at the next epoch, batch 0."

## iq:iv3:distributed-and-systems-coding:13  [severity: minor]
Where: answer paragraphs 3 and 4
Claim: "bisect_left returns the first of them, which is the file that just ended" and "It is right only for windows 0 and 3, which start the first file and the file after the empty ones."
Problem: with starts `[0, 2, 2, 2, 3, 7, 7]`, `bisect_left(2) = 1`. Paragraph 1 calls this "an empty file" (file 1),
and the mutant uses it as file 1. Paragraph 3 says it is "the file that just ended" (file 0), so the two contradict
each other. Window 3 starts file 4 (17 tokens). The file after the empty ones is file 3 (5 tokens), which holds
window 2, and `bisect_left` gets that window wrong.
Fix: "bisect_left returns the first of them, an empty file" and "right only for windows 0 and 3, the first windows of
files 0 and 4".

## iq:iv3:distributed-and-systems-coding:1  [severity: minor]
Where: answer paragraph 2
Claim: "a rank skips, in the reduce-scatter, the chunk it ends up owning, and in the all-gather the chunk just before it"
Problem: in the all-gather, rank $r$ forwards chunks $r, r-1, \ldots, r-P+2$, so the chunk it skips is $r+1$, the one
its right neighbour owns: rank 3 skips chunk 0 and rank 2 skips chunk 3. "Just before it" suggests $r-1$, and a reader
who works it out that way gets the wrong rank pair for $n = 1003$.
Fix: "and in the all-gather chunk $r + 1$, the one its right neighbour owns".

## iq:iv3:distributed-and-systems-coding:22  [severity: minor]
Where: answer paragraph 1
Claim: "Sixteen threads asking for two keys make 2 loads. A plain check-then-compute cache makes 8 loads for 8 threads."
Problem: the stem has sixteen threads asking for the same model file and asks how many loads the plain cache makes.
The answer to that is 16, one per thread. The answer gives instead the numbers of its own test set-up (two keys;
8 threads for the mutant), so the stem's question is never answered directly.
Fix: "With 16 threads on one key: 1 load against 16." Then describe the test's two-key variant.

## iq:iv3:distributed-and-systems-coding:31  [severity: minor]
Where: answer paragraph 4 (and the test)
Claim: "It starts a probe that blocks on an event, then makes 10 more calls while the probe is out."
Problem: the stem asks for 10 *threads* arriving while the probe is out. The test makes the 10 calls one after another
from the main thread (`for _ in range(10): br.call(...)`). Only the mutant is run with 10 threads. Concurrent arrivals
at the real breaker are never exercised.
Fix: run the real breaker's 10 calls on 10 threads started behind a barrier, as the mutant's are. Or say that the
calls are sequential.

## iq:iv3:distributed-and-systems-coding:35  [severity: minor]
Where: answer paragraph 1
Claim: "Updating the weights in place gives torn reads by the thousand"
Problem: the test asserts only TSan's "data race" on the BUGGY build. Built without a sanitizer (`-O1 -DBUGGY`) and run
10 times, the BUGGY test printed `torn=0` 4 times, and `torn=4096`, `8192` or `12288` the other 6. The counter counts
values, not reads: 4096 is one read of a whole vector whose values no longer match its version. So the in-place update
is seen in about half the runs, a few reads at a time. The sanitizer is what makes the bug visible every time.
Fix: "an in-place update is seen only on some runs (torn=0 in 4 of 10 here); ThreadSanitizer reports the data race on
every run."

## iq:iv3:distributed-and-systems-coding:32  [severity: minor]
Where: answer paragraphs 1 and 3
Claim: "1009 retries, which are 10 % of the requests plus the reserve of 10" and "The test checks that case too: after 100 healthy requests, 10 retries are available, and no more."
Problem: 10 % of 10,000 plus 10 is 1010, not 1009. One retry is lost because the first request's 0.1 is capped away
while the bucket is full at 10, leaving 1009.9 tokens. Also, the test checks only that 10 retries succeed
(`all(healthy.can_retry() for _ in range(10))`), not that an 11th fails.
Fix: explain 1009 (the cap drops the first request's earning, and the last 0.9 is never spent), and add
`assert not healthy.can_retry()` to the test.

## iq:iv3:distributed-and-systems-coding:9  [severity: minor]
Where: answer paragraphs 1 and 4 (and Q11 paragraph 3)
Claim: Q9: "this transport cannot send an empty message ... the lab's transport rejects a zero-byte tensor". Q11: "a transport where a zero-byte message has no body and the receiver would block on it"
Problem: `lab.collectives.send` sends a zero-byte frame without complaint (an 8-byte length of 0). It is the receiver
that fails: `torch.frombuffer(bytearray(b""))` raises `ValueError: both buffer length (0) and count (-1) must not be 0`
(checked in `.venv`). So the failure is on the receive side, and on this transport it raises rather than blocks. The
two answers give two different mechanisms, and neither one is what the lab transport does.
Fix: Q9: "the lab transport sends the empty frame, but the receiver cannot build a tensor from zero bytes and raises
ValueError". Q11: give the same reason, or say that other transports may block.

## iq:iv3:distributed-and-systems-coding:10  [severity: minor]
Where: answer paragraph 3
Claim: "In the code every rank sends asynchronously and receives in order"
Problem: `lab.collectives.send` is a blocking `sendall`. The overlap comes only from the kernel's socket buffers. A
piece larger than the buffer blocks the sender until the right neighbour reads it, so the stages are coupled. The code
has nothing asynchronous.
Fix: "each send returns once the piece is in the socket buffer, so a rank can forward piece $i$ while piece $i+1$ is
still arriving; for pieces larger than the buffer, a send waits for the neighbour's receive".

## iq:iv3:distributed-and-systems-coding:23  [severity: minor]
Where: answer paragraph 3 (and the comment on `iv_ordered.hpp` line 33)
Claim: "condition_variable_any::wait(lock, stop_token, pred) ... returns false if it returns because of the stop"; comment: "false once a stop is requested"
Problem: the standard specifies that this wait returns `pred()`. If the stop has been requested and `pred()` is true,
it returns **true**. Probe `cvstop.cpp`: stop already requested, predicate true, and the wait returns 1. So after
destruction starts, a worker whose window still has room takes and tokenizes more inputs, up to `window` of them,
before it exits. The shutdown is still bounded, but not for the reason given.
Fix: "returns pred(); after a stop it returns false only when the predicate is false". To stop at once, test
`if (st.stop_requested()) return;` at the top of the loop.

## iq:iv3:distributed-and-systems-coding:30  [severity: minor]
Where: \iqwrong
Claim: "Validating spans against the file size rather than the data size. A span can then point into the header."
Problem: in this format, spans are relative to the data start (`base + lo`), and `lo >= 0` is checked. Checking
`hi <= len(m)` instead of `hi <= len(m) - base` cannot reach the header. It lets a span run up to `8 + n` bytes past
the end of the file, which `np.frombuffer` then rejects with a buffer-size message.
Fix: "A span can then run past the end of the file by the header's size" (or make the spans absolute, if the point
about the header is wanted).

## iq:iv3:distributed-and-systems-coding:37  [severity: minor]
Where: answer paragraph 4
Claim: "each rank sends k = 10 pairs of an 8-byte index and an 8-byte value, 160 bytes, instead of 200 float32 values, 800 bytes: a fifth."
Problem: the comparison mixes precisions. The value is counted as float64 (the test's dtype), but the dense tensor as
float32. Like for like, it is 160 against 1600 bytes in float64 (a tenth), or 120 (int64 index plus float32 value)
against 800 in float32 (15 %). The test's `2 * k * 8 / (numel * 4) == 0.2` is the same mixed figure, asserted as a
constant.
Fix: compare in one dtype and state it, for example "int64 index + float32 value, 120 bytes against 800".

## iq:iv3:distributed-and-systems-coding:38  [severity: minor]
Where: answer paragraph 1 and the listing
Claim: "copies every tensor with detach().clone() before save returns"
Problem: `{k: v.detach().clone() for k, v in state.items()}` handles only a flat dict of tensors. A real checkpoint
state holds the optimiser's nested `state_dict` and plain integers such as the step, and `v.detach()` raises on both.
An interviewer would ask about this at once.
Fix: one sentence: copy recursively (tensors cloned, containers rebuilt, plain values kept), e.g. with a small
tree-map. The test can add a nested optimiser state.

## iq:iv3:distributed-and-systems-coding:8  [severity: minor]
Where: answer paragraph 1 / test; answer paragraph 4
Claim: "Without jitter they would all take the same value, 0.8 s." The mutant is `fixed = {round(0.1 * 2 ** 3, 3) for _ in clients}` and `len(fixed) == 1`. Also: "The deadline is on the total time slept ... because that is what the caller cares about."
Problem: the "mutant" never runs any retry code. It is a set built from one constant, so its assertion cannot fail,
and the test does not show that a no-jitter `retry` makes the clients collide. Separately, the caller cares about
elapsed time including the calls themselves (each may take seconds to time out), not only the time slept. A deadline
on the time slept lets a retry loop run far past the caller's deadline.
Fix: run `retry` with `rng` replaced by a stub whose `uniform(a, b)` returns `b`, over the 100 clients, and assert
one distinct fourth wait. Say that a production version measures the deadline on an injected monotonic clock,
including call time.

## iq:iv3:distributed-and-systems-coding:36  [severity: minor]
Where: answer paragraph 2
Claim: "it asserts the ratio and the sequential-steps ratio, both 1.75"
Problem: the bytes ratio is measured. The sequential-steps ratio is `assert (14 * nbytes / 8) / (2 * nbytes / 2) == 1.75`,
a constant expression that does not depend on the code. Nothing counts the steps on the slow link.
Fix: count rounds on the cross-node messages in `mesh_harness.Counting` (or the group's `rounds`), or say that the
second ratio is computed, not measured.

No finding: iq:iv3:distributed-and-systems-coding:19, :11 (apart from the one sentence covered under :9), :25, :28, :29, :26, :33, :16, :24, :34, :40, :15, :4, :2, :14, :17, :3, :5, :6
