"""What chapter 21's steps claim, on small cases: an image's token count is the product of its patch counts; the
encoder writes one vector a patch; the engine refuses an image past its block (ports 30710-30711); an encoder in the
decode loop stretches the gaps and a pool does not; an unlimited pool's queue grows in a burst and a limit bounds
it, in bounded time; the exact key separates two images the thumbnail key confuses; a jitter buffer only removes
misses; batching one stream's frames misses by arithmetic; and a barge-in wastes the frames ahead plus the lag."""
import io
import runpy
import shutil
import socket
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.engine_ctl import Engine

STEPS = Path(__file__).resolve().parents[1] / "steps"
needs_both = pytest.mark.skipif(not (shutil.which("g++") and shutil.which("rustc")), reason="no compilers")


def step(name):
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(STEPS / name), run_name="test")


def test_image_tokens_and_encoder_shape():
    count = step("s01_image_tokens.py")["image_tokens"]
    assert count(1920, 1080, 28) == 69 * 39 and count(224, 224, 16) == 196 and count(225, 224, 16) == 15 * 14
    st = step("s02_patch_encoder.py")
    with torch.no_grad():
        out = st["Encoder"]().eval()(torch.rand(1, 3, 64, 96))
    assert out.shape == (1, 4 * 6, 128)


@needs_both
def test_engine_refuses_an_image_past_the_block():
    st = step("s03_split.py")
    with Engine(tier="latency", block_size=2048, port=30710):
        for n, word in ((1764 + 20, "end"), (3136 + 20, "error")):
            with socket.create_connection(("127.0.0.1", 30711), timeout=60) as conn:
                conn.sendall(f"0 {st['OUTPUT']} {' '.join(['7'] * n)}\n".encode())
                assert word in conn.makefile().read().split()


def test_pool_removes_the_stall_and_a_limit_bounds_the_queue():
    loop, pool = step("s04_same_loop.py"), step("s05_pool.py")
    images = loop["arrivals"](4.0, 60)
    gaps, _ = loop["same_loop"](images, 60)
    assert gaps.max() >= loop["STEP"] + loop["ENCODE"] and np.median(gaps) == pytest.approx(loop["STEP"])
    burst = pool["arrivals"](4.0, 120, burst=(60, 80, 15.0))
    start = time.perf_counter()
    free, limited = pool["pool"](burst), pool["pool"](burst, limit=10)
    assert time.perf_counter() - start < 5  # the simulation finishes; the users are the ones who wait
    assert max(free) > 10 and None not in free
    served = [t for t in limited if t is not None]
    assert limited.count(None) > 0 and max(served) <= 10 * pool["ENCODE"] + pool["STEP"] + 1e-9


def test_cache_hits_and_keys():
    st = step("s06_cache.py")
    cache, calls = st["EncoderCache"](2), []
    for image in (b"a", b"b", b"a", b"c", b"b"):
        cache.get(image, encode=lambda x: calls.append(x) or x)
    assert calls == [b"a", b"b", b"c", b"b"] and cache.hits == 1
    keys = step("s07_key.py")
    a = np.full((448, 448, 3), 120, np.uint8)
    b = a.copy()
    b[0, 0] = 121
    assert keys["exact_key"](a) != keys["exact_key"](b) and keys["thumb_key"](a) == keys["thumb_key"](b)


def test_buffer_batching_and_barge_in():
    st = step("s09_jitter.py")
    cost = st["costs"](seed=3)
    missed = [st["play"](cost, b) for b in (0, 1, 2, 4, 8)]
    assert missed == sorted(missed, reverse=True) and missed[0] > 0
    assert st["play"]([0.001] * 10, 0) == 0
    batched = step("s10_batching.py")["batched"]
    assert batched(1)[1] == 0 and batched(4)[1] > 0 and batched(8)[0] < batched(1)[0]
    barge = step("s11_barge_in.py")
    wasted, compute, heard = barge["barge_in"](25, 10, flush=True)
    assert wasted == 35 and compute == pytest.approx(35 * 0.020 / 3) and heard == barge["DETECT"]
    assert barge["barge_in"](25, 10, flush=False)[2] == pytest.approx(barge["DETECT"] + 0.5)
