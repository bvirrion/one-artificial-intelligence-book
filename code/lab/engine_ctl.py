"""Start and stop Book 10 ch. 16's serving engine from Python: the worker in C++, the router in Rust, on loopback.

    with Engine() as engine:                       # LATENCY with a block of 2048: ports 30160 (worker), 30161 (router)
        records = engine.replay(trace)             # lab.loadgen.replay against the router
        engine.stats()                             # the worker's counters: blocks free and cached, steps, compute

On entry: write the model's weights with lab.export (or take the file given), compile lab/engine/worker.cpp and
router.rs into .lab-cache/engine/ under a name made from their bytes and the flags, so that an unchanged source is
not compiled again, start the worker, wait until its port answers, start the router, and wait until a real
one-token request comes back through it. On exit: stop both, by the exact pids this object started, and wait for
them. source= is a directory holding another worker.cpp and router.rs (a mutant, say); the include path still
finds lab/engine/forward.hpp. Weights and binaries live in .lab-cache only: nothing is written to the repository.
"""
import hashlib
import socket
import subprocess
import time
from dataclasses import replace
from pathlib import Path

from lab.export import engine_dir, export_weights, latency_model, read_header
from lab.loadgen import replay

ENGINE = Path(__file__).resolve().parent / "engine"
FAST = ("-O3", "-march=haswell", "-ffast-math")


def build(source: Path, name: str, flags=FAST) -> Path:
    """Compile source/name (worker.cpp or router.rs) into .lab-cache/engine/, once per source and flags."""
    src = Path(source) / name
    key = hashlib.sha256(src.read_bytes() + (ENGINE / "forward.hpp").read_bytes() + repr(flags).encode())
    exe = engine_dir() / f"{src.stem}-{key.hexdigest()[:12]}"
    if not exe.exists():
        tmp = exe.with_name(exe.name + ".tmp")
        if src.suffix == ".cpp":
            cmd = ["g++", "-std=c++20", *flags, "-I", str(ENGINE), "-o", str(tmp), str(src)]
        else:
            cmd = ["rustc", "--edition", "2021", "-O", "-o", str(tmp), str(src)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        tmp.replace(exe)
    return exe


def last_line(out: bytes) -> bytes:
    """The last complete line of out; chapter 19's engine ends a request with "end prompt cached output"."""
    return out[:-1].rpartition(b"\n")[2] if out.endswith(b"\n") else b""


def ask(port, line: str, timeout=5.0) -> str:
    """Send one line, return everything read until the server closes or stops writing for timeout s."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as conn:
        conn.sendall(line.encode())
        out = b""
        while (last_line(out).split(b" ")[0] not in (b"end", b"rejected", b"error")
               and not out.startswith(b"stats")):
            data = conn.recv(1 << 16)
            if not data:
                break
            out += data
        return out.decode()


class Engine:
    def __init__(self, tier="latency", block_size=2048, workers=1, port=30160, flags=FAST, *, slots=8,
                 blocks=2048, limit=0, stamps=False, model=None, weights=None, source=ENGINE):
        if workers != 1:
            raise ValueError("one worker: chapter 16's engine has a single worker process")
        if tier != "latency" and model is None and weights is None:
            from lab.base_model import base_model
            model = base_model(tier)[0]
        self.model = model if model is not None or weights else latency_model(
            replace(latency_model().cfg, block_size=block_size))
        self.weights, self.port, self.flags, self.source = weights, port, flags, Path(source)
        self.slots, self.blocks, self.limit, self.stamps, self.procs = slots, blocks, limit, stamps, []

    def __enter__(self):
        path = Path(self.weights) if self.weights else export_weights(self.model)
        self.digest = read_header(path)["sha256"][:12]
        worker, router = build(self.source, "worker.cpp", self.flags), build(self.source, "router.rs")
        try:
            self._start([worker, path, "--port", self.port, "--slots", self.slots, "--blocks", self.blocks,
                         "--stamps", int(self.stamps)])
            self._wait(lambda: ask(self.port, "stats\n").startswith("stats"))
            self._start([router, self.port + 1, self.port, self.slots, self.limit])
            self._wait(lambda: last_line(ask(self.port + 1, "0 1 1\n").encode()).startswith(b"end"))
        except BaseException:
            self.__exit__()
            raise
        return self

    def _start(self, cmd):
        self.procs.append(subprocess.Popen([str(c) for c in cmd], stdout=subprocess.DEVNULL))

    def _wait(self, ready, seconds=30.0):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if any(p.poll() is not None for p in self.procs):
                raise RuntimeError(f"the engine exited: {[p.returncode for p in self.procs]}")
            try:
                if ready():
                    return
            except OSError:
                pass
            time.sleep(0.02)
        raise TimeoutError(f"the engine was not ready after {seconds} s")

    def __exit__(self, *exc):
        for p in reversed(self.procs):  # these pids only
            p.terminate()
            p.wait()
        self.procs = []

    @property
    def router_port(self):
        return self.port + 1

    def stats(self) -> dict:
        """The worker's counters: free, cached, total, running, waiting, steps, tokens, seconds, hits, model."""
        words = ask(self.port, "stats\n").split()[1:]
        return {k: v if k == "model" else float(v) for k, v in zip(words[::2], words[1::2], strict=True)}

    def replay(self, trace, **kw):
        return replay(trace, "127.0.0.1", self.router_port, **kw)
