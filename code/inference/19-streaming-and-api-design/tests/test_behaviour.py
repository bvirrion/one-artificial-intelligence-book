"""What chapter 19's steps claim, on small cases: the detokeniser releases whole characters and holds back a
stop string, the client's parser keeps a JSON newline and loses a raw one, the router's self-test passes with
cancellation, and a stream cancelled at the router stops the worker and reports what it computed."""
import io
import json
import runpy
import shutil
import socket
import subprocess
import time
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from lab.engine_ctl import Engine

STEPS = Path(__file__).resolve().parents[1] / "steps"
PORT = 30690  # the worker; its router on 30691
needs_both = pytest.mark.skipif(not (shutil.which("g++") and shutil.which("rustc")), reason="no compilers")


def step(name):
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(STEPS / name), run_name="test")


def test_detokenizer_whole_characters_and_stop():
    s07 = step("s07_detok.py")
    tok, detok = s07["TOK"], s07["Detokenizer"]()
    ids = tok.encode("Le café est prêt.")
    out = [detok.feed(t) for t in ids]
    assert "".join(out) == "Le café est prêt." and out.count("") == 2  # one per accented letter
    for piece in out:
        piece.encode("utf8")  # every release is whole characters
    detok, shown = s07["Detokenizer"](" point"), []
    for t in tok.encode("An interval is a point of a periodic market"):
        if not detok.stopped:
            shown.append(detok.feed(t))
    assert "".join(shown) == "An interval is a" and detok.stopped


def test_split_character_raises():
    tok = step("s07_detok.py")["TOK"]
    ids = tok.encode("é")
    assert len(ids) == 2
    with pytest.raises(UnicodeDecodeError):
        tok.vocab[ids[0]].decode("utf8")


class Lines:  # a response as the parser reads it: lines of bytes
    def __init__(self, data):
        self.lines = data.splitlines(keepends=True)

    def __iter__(self):
        return iter(self.lines)


def test_raw_newline_lost_and_json_kept():
    events = step("s04_sse.py")["events"]
    raw = b"data: \n\n\n\ndata: An\n\n"
    assert "".join(events(Lines(raw))) == "An"  # the paragraph break is gone
    good = b"".join(b"data: " + json.dumps({"text": t}).encode() + b"\n\n" for t in ("\n\n", "An"))
    assert "".join(json.loads(e)["text"] for e in events(Lines(good))) == "\n\nAn"


@needs_both
def test_router_self_test(tmp_path):
    exe = tmp_path / "router"
    subprocess.run(["rustc", "--edition", "2021", "-O", "-o", str(exe), str(STEPS / "s09_router.rs")], check=True,
                   capture_output=True)
    assert subprocess.run([str(exe)], capture_output=True, text=True, timeout=60).stdout.strip().endswith("yes")


@needs_both
def test_cancel_stops_the_worker(tmp_path):
    shutil.copy(STEPS / "s09_worker.cpp", tmp_path / "worker.cpp")
    shutil.copy(STEPS / "s09_router.rs", tmp_path / "router.rs")
    tok = step("s07_detok.py")["TOK"]
    line = f"0 100 {' '.join(map(str, tok.encode('The cat sat on the mat.')))}\n".encode()
    with Engine(tier="base", port=PORT, source=tmp_path) as engine:
        before = engine.stats()["tokens"]
        with socket.create_connection(("127.0.0.1", PORT + 1), timeout=10) as conn:
            conn.sendall(line)
            reader = conn.makefile()
            got = [reader.readline() for _ in range(3)]
            conn.shutdown(socket.SHUT_WR)  # the client has gone
            rest = reader.read().splitlines()
        assert all(g.strip().isdigit() for g in got)
        end = rest[-1].split()
        assert end[0] == "end" and len(end) == 4 and int(end[1]) == len(line.split()) - 2
        assert 3 <= int(end[3]) < 100 and int(end[3]) == 3 + len(rest) - 1
        while engine.stats()["running"] or engine.stats()["waiting"]:
            time.sleep(0.01)
        assert engine.stats()["tokens"] - before == int(end[3])  # the end line is the worker's count
