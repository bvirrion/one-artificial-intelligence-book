"""A serving engine in Python for Book 10 ch. 9: slots, a KV cache per slot, and the scheduling loop, in real time.

    engine = PyEngine(model, slots=8, scheduler=Continuous())
    records = engine.run(trace)              # lab.servesim.Record per request, times in seconds from the start
    fit_cost(engine.log["decode"], engine.log["prefill"])     # the service-time model, from the run itself

Each slot has its own position, so rows of one decode step sit at different positions: every row writes its key and
value at its own position and attends to its own positions only, the key mask that lab.gpt does not have. A request
is admitted by a prefill of its whole prompt into a free slot, which writes its first token; then one decode step
over every running slot per iteration writes one token each. Decoding is greedy over the ids not banned (by default
the 16 chat ids). Requests arrive by the wall clock, whatever the engine is doing: an open-loop test. The scheduler
objects are lab.servesim's, and so is Record; a scheduler's arrive, choose and charge hooks are called as there.
"""
import time
from collections import deque

import torch

from lab.kv import SPECIALS
from lab.servesim import Record
from lab.trace import prompt_tokens


class PyEngine:
    def __init__(self, model, slots, scheduler, *, banned=SPECIALS):
        cfg = model.cfg
        self.model, self.slots, self.scheduler, self.banned = model.eval(), slots, scheduler, list(banned)
        shape = (cfg.layers, slots, cfg.heads, cfg.block_size, cfg.head_d)
        self.keys, self.values = torch.zeros(shape), torch.zeros(shape)
        self.position = torch.zeros(slots, dtype=torch.long)
        self.stats = {"steps": 0, "row_steps": 0, "prefills": 0}
        self.log = {"decode": [], "prefill": []}  # (batch, seconds) per decode step, (prompt, seconds) per prefill

    @torch.no_grad()
    def forward(self, slots, ids):
        """Logits (S, n, n_v) for ids (S, n) placed in the given slots after each slot's own position."""
        model, (S, n) = self.model, ids.shape
        start = self.position[slots]
        where = start[:, None] + torch.arange(n)  # (S, n) every token's position
        if int(where.max()) >= model.cfg.block_size:
            raise ValueError(f"position {int(where.max())} >= block size {model.cfg.block_size}")
        end = int(where.max()) + 1
        visible = torch.arange(end)[None, None, :] <= where[:, :, None]  # (S, n, end): own past and present only
        x = model.token(ids) + model.position(where)
        for layer, block in enumerate(model.blocks):
            a, h = block.attention, block.norm1(x)
            q = a.split(a.query(h))
            self.keys[layer, slots[:, None], :, where] = a.key(h).view(S, n, a.heads, a.head_d)
            self.values[layer, slots[:, None], :, where] = a.value(h).view(S, n, a.heads, a.head_d)
            k, v = self.keys[layer, slots, :, :end], self.values[layer, slots, :, :end]
            scores = (q @ k.transpose(-2, -1) / a.head_d**0.5).masked_fill(~visible[:, None], float("-inf"))
            x = x + a.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(S, n, -1))
            x = x + block.feed_forward(block.norm2(x))
        self.position[slots] += n
        return model.head(model.norm(x))

    def pick(self, logits):
        logits = logits.clone()
        logits[:, self.banned] = float("-inf")
        return logits.argmax(dim=-1)

    def prefill(self, slot, ids):
        """A new sequence in slot: its prompt from position 0. Returns its first token."""
        self.position[slot] = 0
        self.stats["prefills"] += 1
        return int(self.pick(self.forward(torch.tensor([slot]), torch.tensor([ids]))[:, -1])[0])

    def decode(self, slots, last):
        """One token for each of the slots, given each one's last token."""
        self.stats["steps"] += 1
        self.stats["row_steps"] += len(slots)
        return self.pick(self.forward(torch.tensor(slots), torch.tensor(last)[:, None])[:, -1]).tolist()

    def release(self, slot, free):
        free.append(slot)

    def run(self, trace, *, timeout=None, tokens=prompt_tokens):
        """Serve the trace, arrivals by the wall clock, and return one Record per request, in trace order.
        timeout: seconds after which a run that has not finished raises TimeoutError."""
        order = sorted(range(len(trace)), key=lambda i: trace[i].t)
        self.records = records = [Record(i, r.t, prompt=r.prompt, output=r.output, tenant=r.tenant)
                                  for i, r in enumerate(trace)]  # kept, so that a run that raises can be read
        self.ids = {}  # slot -> the tokens it has written
        waiting, running, free, nxt = deque(), {}, list(range(self.slots))[::-1], 0
        choose, charge, arrive = (getattr(self.scheduler, h, None) for h in ("choose", "charge", "arrive"))
        start = time.perf_counter()
        while nxt < len(order) or waiting or running:
            now = time.perf_counter() - start
            if timeout is not None and now > timeout:
                raise TimeoutError(f"{len(waiting)} waiting and {len(running)} running after {timeout} s")
            while nxt < len(order) and trace[order[nxt]].t <= now:
                if arrive is not None:
                    arrive(waiting, trace, order[nxt])
                waiting.append(order[nxt])
                nxt += 1
            for _ in range(min(self.scheduler.admit(waiting, len(running), self.slots), len(free))):
                if choose is not None:
                    k = choose(waiting, trace, now)
                    waiting.rotate(-k)
                    first = waiting.popleft()
                    waiting.rotate(k)
                    waiting.appendleft(first)
                rec, slot = records[waiting.popleft()], free.pop()
                if charge is not None:
                    charge(rec.tenant, rec.prompt, 1)
                rec.start = time.perf_counter() - start
                self.ids[slot] = [self.prefill(slot, tokens(trace[rec.index]))]
                rec.first = time.perf_counter() - start
                self.log["prefill"].append((rec.prompt, rec.first - rec.start))
                rec.times.append(rec.first)
                running[slot] = rec
            busy = [s for s, rec in running.items() if len(rec.times) < rec.output]
            if busy:
                began = time.perf_counter()
                for s, token in zip(busy, self.decode(busy, [self.ids[s][-1] for s in busy]), strict=True):
                    self.ids[s].append(token)
                    running[s].times.append(time.perf_counter() - start)
                    if charge is not None:
                        charge(running[s].tenant, 0, 1)
                self.log["decode"].append((len(busy), time.perf_counter() - began))
            for s in [s for s, rec in running.items() if len(rec.times) >= rec.output]:
                rec = running.pop(s)
                rec.done, rec.tokens = time.perf_counter() - start, self.ids[s]
                self.release(s, free)
            if not running and not waiting and nxt < len(order):
                time.sleep(max(0.0, trace[order[nxt]].t - (time.perf_counter() - start)))
            elif not busy and not free and waiting:
                time.sleep(0.001)  # every slot is held and none is decoding: only a leak does this
        return records
