"""What the chapter claims, within tolerances, on short runs: this is what CI checks. Fingerprints are compared only within one machine."""
import math
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import PeerLost, _recv, agree, all_reduce_mean, connect, digest, global_batch
from lab.model import TinyGPT
from lab.trainer import split

HERE = Path(__file__).resolve().parents[1]
WORLD, STEPS, EVERY = 3, 60, 20


def corpus():
    tok, tokens = load_sample()
    return tok, split(tokens)[0]


def train(rank, port, path, full_state, kill):
    tok, data = corpus()
    torch.manual_seed(1)
    model = TinyGPT(tok.vocab_size, d=16, block_size=16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    start = 0
    if os.path.exists(path):
        state = torch.load(path)
        model.load_state_dict(state["model"])
        if full_state:
            opt.load_state_dict(state["opt"])
            g.set_state(state["generator"])
        start = state["step"]
    group = connect(rank, WORLD, port, timeout=30.0)
    for step in range(start, STEPS):
        if kill == (rank, step):
            os.kill(os.getpid(), signal.SIGKILL)
        x, y = global_batch(data, g, WORLD, 4, 16, rank)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        all_reduce_mean(group, model.parameters())
        opt.step()
        if rank == 0 and (step + 1) % EVERY == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "generator": g.get_state(), "step": step + 1},
                       path + ".tmp")
            os.replace(path + ".tmp", path)
    agree(group, digest(model))
    if rank == 0:
        with open(path + ".digest", "w", encoding="utf8") as f:
            f.write(digest(model))


def worker(*args):
    try:
        train(*args)
    except PeerLost:
        os._exit(3)


def run(tmp_path, name, port, full_state=True, kills=()):
    path = str(tmp_path / f"{name}.pt")
    ctx = mp.get_context("fork")
    for attempt in range(len(kills) + 1):
        kill = kills[attempt] if attempt < len(kills) else None
        workers = [ctx.Process(target=worker, args=(r, port + attempt, path, full_state, kill)) for r in range(WORLD)]
        for p in workers:
            p.start()
        while any(p.is_alive() for p in workers) and not any(p.exitcode for p in workers):
            time.sleep(0.01)
        for p in workers:
            p.join(timeout=2.0)
        for p in workers:
            if p.is_alive():
                p.kill()
            p.join()
    return Path(path + ".digest").read_text(encoding="utf8")


def test_resume_after_kills_matches_within_this_machine(tmp_path):
    unbroken = run(tmp_path, "unbroken", 29800)
    assert unbroken == run(tmp_path, "again", 29810)
    assert unbroken == run(tmp_path, "killed", 29820, kills=[(1, 30), (0, 50)])


def test_weights_only_finishes_and_differs(tmp_path):
    unbroken = run(tmp_path, "unbroken", 29830)
    assert unbroken != run(tmp_path, "weights", 29840, full_state=False, kills=[(1, 30)])


def test_torn_file_cannot_be_read(tmp_path):
    path = tmp_path / "torn.pt"
    torch.save({"a": torch.ones(1000)}, path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(RuntimeError):
        torch.load(path)


def test_timeout_turns_silence_into_peer_lost():
    ctx = mp.get_context("fork")
    silent = ctx.Process(target=lambda: (connect(1, 2, 29850), time.sleep(30)))
    silent.start()
    group = connect(0, 2, 29850, timeout=0.2)
    start = time.time()
    with pytest.raises(PeerLost):
        _recv(group.peers[1])
    assert time.time() - start < 5
    silent.kill()
    silent.join()


@pytest.mark.reference
def test_fsync_is_not_what_the_kill_test_tests(tmp_path):
    """The chapter says this test cannot see the fsync: without it, the same kill still gives the same bits."""
    source = (HERE / "steps" / "s05_atomic.py").read_text(encoding="utf8")
    line = "        os.fsync(f.fileno())\n"
    assert line in source
    copy = tmp_path / "no_fsync.py"
    copy.write_text(source.replace(line, "").replace("4, 600, 29500, 100", "4, 600, 29860, 100"), encoding="utf8")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    printed = subprocess.run([sys.executable, str(copy)], capture_output=True, text=True, check=True, env=env, timeout=300).stdout
    target = (HERE / "outputs" / "s05_atomic.txt").read_text(encoding="utf8").splitlines()[-1]
    assert printed.splitlines()[-1] == target


def test_a_trainer_that_ignores_its_checkpoints_fails_the_acceptance_test(tmp_path):
    """It would reach the right bits by restarting from zero: the resume points must stop it, on any machine."""
    source = (HERE / "steps" / "s06_kills.py").read_text(encoding="utf8")
    assert "    if os.path.exists(CKPT):\n" in source
    copy = tmp_path / "ignores.py"
    text = source.replace("    if os.path.exists(CKPT):\n", "    if False:\n").replace("600, 29500, 100", "600, 29870, 100")
    copy.write_text(text, encoding="utf8")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    done = subprocess.run([sys.executable, str(copy)], capture_output=True, text=True, env=env, timeout=300)
    assert done.returncode != 0 and "attempt 1 started at step 0" in done.stderr


def test_the_supervisor_lets_a_slow_rank_0_finish(tmp_path):
    source = (HERE / "steps" / "s06_kills.py").read_text(encoding="utf8")
    old = "    agree(group, digest(model))\n    if rank == 0:\n"
    assert old in source
    slow = old + "        time.sleep(1.5)\n"
    copy = tmp_path / "slow.py"
    copy.write_text(source.replace(old, slow).replace("600, 29500, 100", "600, 29880, 100"), encoding="utf8")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    printed = subprocess.run([sys.executable, str(copy)], capture_output=True, text=True, env=env, timeout=300).stdout
    assert "val " in printed and "identical to the unbroken run" in printed


def test_simulation_follows_the_exact_formula():
    source = (HERE / "steps" / "s10_interval.py").read_text(encoding="utf8").split("\nprint(")[0]
    names = {}
    exec(source, names)
    C, M = names["C"], names["M"]
    for interval in (50, 100, 200):
        measured = sum(names["overhead"](interval, s) for s in range(20)) / 20
        exact = M * (math.exp((interval + C) / M) - 1) / interval - 1
        assert abs(measured - exact) < 0.02
    assert math.sqrt(2 * C * M) == pytest.approx(100)
