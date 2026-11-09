"""Sampling, grading and learning as three processes (Book 9 ch. 20).

A sampler writes replies with a copy of the policy, a grader scores them with the environment,
a learner turns rewards into updates and sends the new weights back. Each process has an inbox:
a server socket on 127.0.0.1, one reader thread per connection, and a bounded queue.Queue. A
sender's put waits for the reader's acknowledgement, and the reader acknowledges only once the
message is in the queue, so a full queue stops its senders: that is the backpressure. Messages
are pickled and framed with lab.ddp's length prefix (_send, _recv), imported and never edited.

run_system(cfg) starts the three processes, runs `updates` updates, and returns a History:
the learner's score curve, the time each process spent working, the queue depths it saw, the
staleness of every batch it trained on, and the counters of lost work. Options stage the
chapter's failures: a grader stuck on a program that never ends (fail="hang") or killed
(fail="crash"), rewards matched by position after the grader reorders them (match="position"),
and puts with no timeout. stale_trial measures staleness in one process, and simulate is a
discrete-event model of many workers. Ports: Book 9's range, from 31000.
"""

import io
import multiprocessing as mp
import pickle
import queue
import random
import socket
import threading
import time
from dataclasses import dataclass, field

import torch

from lab.ddp import PeerLost, _recv, _send

BASE_PORT = 31000


# Inboxes and channels.
class Inbox:
    """A server socket whose reader threads put every message into one bounded queue; a sender
    is acknowledged only after its message is in the queue."""

    def __init__(self, port: int, cap: int = 0):
        self.q = queue.Queue(maxsize=cap)
        self.server = socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", port))
        self.server.listen(8)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self._read, args=(conn,), daemon=True).start()

    def _read(self, conn):
        try:
            while True:
                msg = pickle.loads(_recv(conn))
                self.q.put(msg)  # blocks while the queue is full
                conn.sendall(b"k")
        except (PeerLost, OSError):
            return

    def get(self, timeout=None):
        return self.q.get(timeout=timeout)


class Channel:
    """The sending end: put(msg) returns once the receiver's queue holds it, or raises
    PeerLost after `timeout` seconds (None waits for ever)."""

    def __init__(self, port: int, timeout=None):
        for _ in range(6000):  # a minute: a worker may still be loading its model
            try:
                self.conn = socket.create_connection(("127.0.0.1", port))
                break
            except ConnectionRefusedError:
                time.sleep(0.01)
        else:
            raise PeerLost(f"nothing listens on {port}")
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.conn.settimeout(timeout)

    def put(self, msg) -> None:
        _send(self.conn, pickle.dumps(msg))
        try:
            if self.conn.recv(1) != b"k":
                raise PeerLost("connection closed")
        except (TimeoutError, OSError) as e:
            raise PeerLost(str(e)) from e


def pack(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def unpack(data: bytes):
    return torch.load(io.BytesIO(data), weights_only=True)


# The three jobs.
@dataclass
class Config:
    env: dict = field(default_factory=lambda: {"name": "add"})
    policy: str = "add"
    sft: int = 900
    seed: int = 1
    updates: int = 40
    k: int = 4
    prompts: int = 16
    lr: float = 3e-4
    mode: str = "sync"         # "sync": wait for new weights; "async": sample with old ones
    max_stale: int = 2         # async: the sampler waits when this many batches are unsettled
    cap: int = 0               # inbox capacity (0: unbounded)
    match: str = "id"          # "position" is the staged bug
    reorder: bool = True       # the grader returns the quickest grades first
    timeout: float | None = None  # seconds a put or a get may wait (None: for ever)
    supervise: bool = False    # restart a grader that makes no progress for `timeout` seconds
    beat: float = 0.0          # seconds between the grader's heartbeats (0: none)
    liveness: str = "progress"  # "beat" is the staged bug: any heartbeat counts as alive
    fail: str = "none"         # "hang" or "crash": the grader fails at batch fail_at
    fail_at: int = 5
    port: int = BASE_PORT
    measure_every: int = 10
    n_measure: int = 200


def _model(cfg: Config):
    from lab.env_kit import start_policy

    torch.manual_seed(cfg.seed)
    return start_policy(cfg.policy, cfg.sft, cfg.seed)


def sampler_main(cfg: Config):
    """Write k replies to each of `prompts` prompts with the latest weights, send the batch to
    the learner (tokens) and to the grader (texts), and repeat. In sync mode it waits until the
    learner has settled (trained on or dropped) every batch sent; in async mode it waits only
    when more than max_stale batches are unsettled. It runs until the learner kills it."""
    from lab.env_kit import make_env
    from lab.rollouts import replies, sample_rollouts

    torch.set_num_threads(1)
    inbox = Inbox(cfg.port + 2, cap=0)
    model, tok = _model(cfg)
    to_learner, to_grader = Channel(cfg.port, cfg.timeout), Channel(cfg.port + 1, cfg.timeout)
    env, rng = make_env(**cfg.env), random.Random(cfg.seed)
    version, settled, busy, batch = -1, 0, 0.0, 0
    to_learner.put(("ready", "sampler"))
    while True:
        while True:  # take every message waiting; block when the rules say so
            must_wait = version < 0 or (cfg.mode == "sync" and settled < batch) or \
                (cfg.mode == "async" and batch - settled > cfg.max_stale)
            try:
                msg = inbox.get(timeout=None if must_wait else 0)
            except queue.Empty:
                break
            settled = msg[1]  # batches the learner has trained on or dropped
            if msg[0] == "weights":
                version = msg[2]
                model.load_state_dict(unpack(msg[3]))
        t0 = time.perf_counter()
        seeds = [rng.randrange(10**9) for _ in range(cfg.prompts)]
        ids = [tok.encode(env.reset(s)) for s in seeds]
        with torch.no_grad():
            ro = sample_rollouts(model, ids, model.cfg.block_size - len(ids[0]), k=cfg.k,
                                 stop=tok.stop, seed=rng.randrange(10**9), forbid=[tok.pad])
        texts = replies(tok, ro)
        sids = [batch * 10**6 + i for i in range(len(texts))]
        busy += time.perf_counter() - t0
        rollout = {"prompts": ro.prompts, "actions": ro.actions, "logp": ro.logp,
                   "mask": ro.mask, "lengths": ro.lengths}
        items = [(sid, seeds[i // cfg.k], text)
                 for i, (sid, text) in enumerate(zip(sids, texts, strict=True))]
        try:
            to_grader.put(("grade", batch, items))
        except PeerLost:
            if not cfg.supervise:
                raise
            to_grader = Channel(cfg.port + 1, cfg.timeout)  # the restarted grader
            to_grader.put(("grade", batch, items))
        to_learner.put(("rollout", batch, version, sids, pack(rollout), busy))
        batch += 1


def grader_main(cfg: Config):
    """Score every reply of a batch in a fresh reset of its seed and send (id, reward) pairs to
    the learner, quickest first when cfg.reorder. Fails as cfg.fail says, at batch fail_at."""
    import os

    from lab import tinycode as tc
    from lab.env_kit import make_env

    torch.set_num_threads(1)
    inbox = Inbox(cfg.port + 1, cap=cfg.cap)
    to_learner = Channel(cfg.port, cfg.timeout)
    env, busy, done = make_env(**cfg.env), 0.0, [0]
    to_learner.put(("ready", "grader"))
    if cfg.beat:
        threading.Thread(target=_beats, args=(cfg, done), daemon=True).start()
    while True:
        _, batch, items = inbox.get()
        if batch == cfg.fail_at and cfg.fail == "crash":
            os._exit(1)
        if batch == cfg.fail_at and cfg.fail == "hang":
            tc.run("1j", 0, limit=None)  # a program that never ends, run with no step limit
        t0 = time.perf_counter()
        graded = []
        for sid, seed, text in items:
            env.reset(seed)
            graded.append((len(text), sid, env.step(text)[1]))
        if cfg.reorder:
            graded.sort(key=lambda g: g[0])  # short replies first: they are graded soonest
        busy += time.perf_counter() - t0
        done[0] += 1
        to_learner.put(("reward", batch, [(sid, r) for _, sid, r in graded], inbox.q.qsize(),
                        busy))


def _beats(cfg: Config, done: list) -> None:
    """A heartbeat thread: it reports the batches graded so far every cfg.beat seconds, and it
    goes on beating while the main loop is stuck."""
    ch = Channel(cfg.port, cfg.timeout)
    while True:
        time.sleep(cfg.beat)
        ch.put(("beat", "grader", done[0]))


@dataclass
class History:
    points: list = field(default_factory=list)
    busy: dict = field(default_factory=dict)
    waited: dict = field(default_factory=dict)  # the learner's wait for messages
    depths: list = field(default_factory=list)  # (seconds, grader queue, learner queue)
    measuring: float = 0.0
    stale: list = field(default_factory=list)
    lost: int = 0
    restarts: int = 0
    beats: int = 0
    wall: float = 0.0
    updates: int = 0
    error: str = ""
    stop: bool = False  # set from another thread: the learner stops at its next message


def match(sids: list, pairs: list, how: str = "id") -> list:
    """The rewards for the samples sids, from the grader's (id, reward) pairs."""
    if how == "position":
        return [r for _, r in pairs]  # the bug: the i-th reward for the i-th sample
    by_id = dict(pairs)
    return [by_id[s] for s in sids]


def _healthy(cfg: Config) -> Config:
    from dataclasses import replace

    return replace(cfg, fail="none")


def _start(target, cfg):
    p = mp.get_context("spawn").Process(target=target, args=(cfg,), daemon=True)
    p.start()
    return p


def run_system(cfg: Config, h: History | None = None) -> History:
    """The learner: start the sampler and the grader, then for each update take one batch of
    rollouts and its rewards, match them, take a policy-gradient step, and send the weights.
    With cfg.supervise, a grader that has graded nothing new for cfg.timeout seconds while work
    is waiting is killed and restarted, and the batches it held are dropped and counted. Pass
    a History as h to watch it fill from another thread."""
    from lab.env_kit import make_env, policy_score
    from lab.rl_llm import pg_step
    from lab.rollouts import Rollout

    torch.set_num_threads(1)
    model, tok = _model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    inbox = Inbox(cfg.port, cap=cfg.cap)
    procs = {"sampler": _start(sampler_main, cfg), "grader": _start(grader_main, cfg)}
    to_sampler = Channel(cfg.port + 2, cfg.timeout)
    h, rollouts, rewards = h if h is not None else History(), {}, {}
    h.points.append({"update": 0, "wall": 0.0,
                     "score": policy_score(model, tok, make_env(**cfg.env), cfg.n_measure)})
    ready = set()
    while len(ready) < 2:  # both workers have loaded their model and opened their inbox
        msg = inbox.get(timeout=300)
        if msg[0] == "ready":
            ready.add(msg[1])
    start = time.perf_counter()
    to_sampler.put(("weights", 0, 0, pack(model.state_dict())))
    busy, waited, settled, update = 0.0, 0.0, 0, 0
    last_progress, progress, done_before = start, 0, 0.0
    try:
        while update < cfg.updates and not h.stop:
            t0 = time.perf_counter()
            try:
                msg = inbox.get(timeout=cfg.timeout)
            except queue.Empty:
                if not cfg.supervise:
                    raise
                msg = ("idle",)
            waited += time.perf_counter() - t0
            if msg[0] == "beat":
                h.beats += 1
                if cfg.liveness == "beat" or msg[2] > progress:
                    progress, last_progress = msg[2], time.perf_counter()
            elif msg[0] == "rollout":
                rollouts[msg[1]] = msg[2:5]
                h.busy["sampler"] = msg[5]
            elif msg[0] == "reward":
                rewards[msg[1]] = msg[2]
                last_progress = time.perf_counter()
                h.depths.append((round(last_progress - start, 3), msg[3], inbox.q.qsize()))
                h.busy["grader"] = done_before + msg[4]
            waiting = set(rollouts) - set(rewards)
            dead = not procs["grader"].is_alive()
            if cfg.supervise and (dead or waiting and time.perf_counter() - last_progress
                                  > cfg.timeout):
                procs["grader"].kill()
                procs["grader"].join()
                h.lost += len(waiting)
                for b in waiting:
                    rollouts.pop(b)
                settled += len(waiting)
                done_before = h.busy.get("grader", 0.0)
                procs["grader"] = _start(grader_main, _healthy(cfg))
                h.restarts += 1
                last_progress, progress = time.perf_counter(), 0
                to_sampler.put(("settled", settled))
            both = sorted(set(rollouts) & set(rewards))
            if not both:
                continue
            t0 = time.perf_counter()
            version, sids, data = rollouts.pop(both[0])
            pairs = rewards.pop(both[0])
            r = match(sids, pairs, cfg.match)
            pg_step(model, Rollout(**unpack(data)), r, opt, cfg.k, forbid=[tok.pad])
            update, settled = update + 1, settled + 1
            h.updates = update
            h.stale.append(update - 1 - version)
            to_sampler.put(("weights", settled, update, pack(model.state_dict())))
            busy += time.perf_counter() - t0
            if update % cfg.measure_every == 0:  # not counted: a real run measures aside
                t1 = time.perf_counter()
                h.points.append({"update": update, "wall": t1 - start - h.measuring,
                                 "score": policy_score(model, tok, make_env(**cfg.env),
                                                       cfg.n_measure)})
                h.measuring += time.perf_counter() - t1
    except (queue.Empty, PeerLost) as e:
        h.error = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
    h.wall = time.perf_counter() - start - h.measuring
    h.busy["learner"], h.waited["learner"] = busy, waited
    for p in procs.values():
        p.kill()
        p.join()
    inbox.server.close()
    return h


# The three jobs in one process, timed.
def time_phases(env: dict, policy: str = "add", sft: int = 900, updates: int = 20,
                seed: int = 1, k: int = 4, prompts: int = 16) -> dict:
    """The loop of env_kit.env_rl in one process, each update's three phases timed in seconds:
    sampling the replies, grading them, and the policy-gradient step."""
    from lab.env_kit import make_env, start_policy
    from lab.rl_llm import pg_step
    from lab.rollouts import replies, sample_rollouts

    torch.manual_seed(seed)
    model, tok = start_policy(policy, sft, seed)
    e, rng = make_env(**env), random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    out = {"sample": [], "grade": [], "learn": []}
    for _ in range(updates):
        t0 = time.perf_counter()
        seeds = [rng.randrange(10**9) for _ in range(prompts)]
        ids = [tok.encode(e.reset(s)) for s in seeds]
        with torch.no_grad():
            ro = sample_rollouts(model, ids, model.cfg.block_size - len(ids[0]), k=k,
                                 stop=tok.stop, seed=rng.randrange(10**9), forbid=[tok.pad])
        texts = replies(tok, ro)
        t1 = time.perf_counter()
        r = []
        for i, text in enumerate(texts):
            e.reset(seeds[i // k])
            r.append(e.step(text)[1])
        t2 = time.perf_counter()
        pg_step(model, ro, r, opt, k, forbid=[tok.pad])
        t3 = time.perf_counter()
        for name, d in zip(out, (t1 - t0, t2 - t1, t3 - t2), strict=True):
            out[name].append(d)
    return out


# Staleness in one process: sample with the weights of `staleness` updates ago.
def stale_trial(staleness: int = 0, seed: int = 1, updates: int = 200, sft: int = 900,
                k: int = 4, prompts: int = 16, lr: float = 3e-4, every: int = 20,
                n: int = 400) -> dict:
    """RL on AddEnv as env_kit.env_rl does it, except that each batch is sampled by the policy
    as it was `staleness` updates earlier and the update is plain REINFORCE on the current
    policy, with no importance correction. Logged per update: the reward, and the mean absolute
    log-ratio per token between the current and the sampling policy, the check that tells a
    stale batch from a fresh one."""
    import collections
    import copy

    from lab.env_kit import AddEnv, policy_score, start_policy
    from lab.rl_llm import logp_of_rollout, pg_step
    from lab.rollouts import replies, sample_rollouts

    model, tok = start_policy("add", sft, seed)
    behind = collections.deque([copy.deepcopy(model.state_dict())], maxlen=staleness + 1)
    sampler = copy.deepcopy(model)
    env, rng = AddEnv(), random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    points, rows = [{"update": 0, "score": policy_score(model, tok, AddEnv(), n)}], []
    for u in range(1, updates + 1):
        sampler.load_state_dict(behind[0])
        seeds = [rng.randrange(10**9) for _ in range(prompts)]
        ids = [tok.encode(env.reset(s)) for s in seeds]
        with torch.no_grad():
            ro = sample_rollouts(sampler, ids, model.cfg.block_size - len(ids[0]), k=k,
                                 stop=tok.stop, seed=rng.randrange(10**9), forbid=[tok.pad])
            now = logp_of_rollout(model, ro, 1.0, [tok.pad])
            ratio = ((now - ro.logp).abs() * ro.mask).sum().item() / ro.mask.sum().item()
        r = []
        for i, text in enumerate(replies(tok, ro)):
            env.reset(seeds[i // k])
            r.append(env.step(text)[1])
        pg_step(model, ro, r, opt, k, forbid=[tok.pad])
        behind.append(copy.deepcopy(model.state_dict()))
        rows.append({"update": u, "reward": sum(r) / len(r), "log_ratio": ratio})
        if u % every == 0:
            points.append({"update": u, "score": policy_score(model, tok, AddEnv(), n)})
    return {"points": points, "rows": rows}


def _stale_deps() -> tuple:
    from lab.env_kit import AddEnv, policy_score, start_policy
    from lab.reasoning import TRAINING, trained
    from lab.rl_llm import logp_of_rollout, pg_step
    from lab.rollouts import replies, sample_rollouts

    return (AddEnv, policy_score, start_policy, trained, logp_of_rollout, pg_step,
            sample_rollouts, replies, *TRAINING)


stale_trial.deps = _stale_deps()


# A discrete-event model of many workers.
def simulate(samplers: int, graders: int, sample_time, grade_time, learn_time: float,
             batches_per_update: int = 1, updates: int = 2000, max_stale: int = 4,
             seed: int = 0) -> dict:
    """Samplers each make one batch at a time (sample_time(rng) seconds, with the weights of
    the moment), graders grade one batch at a time (grade_time(rng)), and the learner takes
    `batches_per_update` graded batches per update (learn_time seconds). A sampler waits while
    more than max_stale updates' worth of batches are made and not yet learned from. Returns
    the learner's, the samplers' and the graders' busy shares, updates per second and the mean
    staleness in updates. A model, not a measurement."""
    import heapq

    rng = random.Random(seed)
    t, events, seq = 0.0, [], 0
    version, idle, grade_queue, learn_queue = 0, 0, [], []
    free_graders, learner_free, learner_busy = graders, True, 0.0
    busy_s = busy_g = 0.0
    made, stale = 0, []
    room = max_stale * batches_per_update

    def push(at, kind, data=None):
        nonlocal seq
        heapq.heappush(events, (at, seq, kind, data))
        seq += 1

    def sample():
        nonlocal made
        d = sample_time(rng)
        made += 1
        push(t + d, "sampled", (version, d))

    for _ in range(samplers):
        if made - version * batches_per_update < room:
            sample()
        else:
            idle += 1
    while events and version < updates:
        t, _, kind, data = heapq.heappop(events)
        if kind == "sampled":  # work is counted when it is done, so no share exceeds 1
            grade_queue.append(data[0])
            busy_s, idle = busy_s + data[1], idle + 1
        elif kind == "graded":
            free_graders += 1
            learn_queue.append(data[0])
            busy_g += data[1]
        elif kind == "learned":
            version, learner_free = version + 1, True
            learner_busy += learn_time
        while idle and made - version * batches_per_update < room:
            idle -= 1
            sample()
        while free_graders and grade_queue:
            free_graders -= 1
            d = grade_time(rng)
            push(t + d, "graded", (grade_queue.pop(0), d))
        if learner_free and len(learn_queue) >= batches_per_update:
            used = [learn_queue.pop(0) for _ in range(batches_per_update)]
            stale += [version - v for v in used]
            learner_free = False
            push(t + learn_time, "learned")
    return {"learner_busy": learner_busy / t, "sampler_busy": busy_s / (samplers * t),
            "grader_busy": busy_g / (graders * t), "updates_per_s": version / t,
            "staleness": sum(stale) / max(len(stale), 1)}
