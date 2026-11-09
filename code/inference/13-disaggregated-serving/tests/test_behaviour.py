"""Chapter 13's split does what the prose says, on lab.export's untrained model of BASE's shape: the two C++ workers
give one process's tokens, resuming one position early or streaming the first token twice does not, two workers that
both send before they read hang and a reader thread does not; the bytes are the formula's; the Python decode worker
admits arrivals, and without admission a full pool raises; the simulator charges the transfer to the second token."""
import socket
import struct
import subprocess
from pathlib import Path

import pytest
import torch
from lab.export import export_weights, latency_model
from lab.kv import generate_cached
from lab.trace import Request

# The steps fork their workers: a process whose thread pool already ran can hang in the child, so one thread.
torch.set_num_threads(1)
STEPS = Path(__file__).resolve().parents[1] / "steps"
PROMPT = [330, 428, 291, 259, 262, 109, 403, 434]
LATENCY = "from lab.export import latency_model\nfrom lab.chat import load_tokenizer\n" \
          "model, tok = latency_model(), load_tokenizer()"
ENGINE = Path(__file__).resolve().parents[4] / "code" / "lab" / "engine"


def load(step, stop=None, replace=()):
    src = (STEPS / step).read_text(encoding="utf8").replace("model, tok = base_model()", LATENCY)
    for old, new in replace:
        assert old in src
        src = src.replace(old, new)
    ns: dict = {"__name__": "test"}
    exec(src[:src.index(stop)] if stop else src, ns)
    return ns


def build(step, tmp_path):
    """The C++ program of a shell step, compiled into tmp_path."""
    text = (STEPS / step).read_text(encoding="utf8")
    source = text[text.index("<<'CPP'\n") + 8:text.index("\nCPP\n")]
    (tmp_path / "split.cpp").write_text(source)
    exe = tmp_path / "split"
    subprocess.run(["g++", "-std=c++20", "-O2", "-pthread", "-I", str(ENGINE), "-o", str(exe),
                    str(tmp_path / "split.cpp")], check=True)
    return exe


@pytest.fixture(scope="module")
def model():
    return latency_model()


@pytest.fixture(scope="module")
def weights(model, tmp_path_factory):
    return export_weights(model, tmp_path_factory.mktemp("w") / "latency.oaiw")


def pair(exe, weights, port, prompt, count=16, wait=60):
    decode = subprocess.Popen([str(exe), "decode", str(weights), str(port), str(count)], stdout=subprocess.PIPE,
                              text=True)
    try:
        pre = subprocess.run([str(exe), "prefill", str(weights), str(port), *map(str, prompt)],
                             capture_output=True, text=True, timeout=wait)
        out, _ = decode.communicate(timeout=wait)
    finally:
        decode.kill()
    return pre, out


def stream(pre, out):
    first = int(pre.stdout.split("first token ")[1].split(",")[0])
    return [first] + [int(i) for i in out.split("tokens")[1].split()]


def alone(model, n=16):
    return generate_cached(model, torch.tensor([PROMPT]), n, temperature=0)[0, len(PROMPT):].tolist()


def test_split_equals_one_process(model, weights, tmp_path):
    pre, out = pair(build("s03_two_procs.sh", tmp_path), weights, 30630, PROMPT)
    assert "sent 32776 bytes" in pre.stdout and "received 32776 bytes, cache at position 8" in out
    assert stream(pre, out) == alone(model)


def test_off_by_one_and_twice_are_wrong(model, weights, tmp_path):
    pre, out = pair(build("s06_off_by_one.sh", tmp_path), weights, 30631, PROMPT)
    assert "sent 28680 bytes" in pre.stdout and stream(pre, out) != alone(model)
    pre, out = pair(build("s07_first_token.sh", tmp_path), weights, 30632, PROMPT)
    tokens = stream(pre, out)
    assert len(tokens) == 17 and tokens[0] == tokens[1] and tokens[1:] == alone(model)


def test_both_wait_hangs_and_a_reader_thread_does_not(weights, tmp_path):
    prompt = list(range(300, 400))
    with pytest.raises(subprocess.TimeoutExpired):  # the timeout in a test is what catches a deadlock
        pair(build("s08_both_wait.sh", tmp_path), weights, 30633, prompt, wait=5)
    pre, out = pair(build("s09_reader_thread.sh", tmp_path), weights, 30634, prompt, wait=30)
    assert pre.stdout.count("came back with 471040 bytes") == 2 and out.count("done and sent back") == 2


def test_transfer_bytes_formula():
    ns = load("s04_transfer_bytes.py", "\nCASES = ")
    assert ns["kv_bytes"](ns["BASE"], 8, 4) == 32_776
    assert ns["kv_bytes"](ns["LLAMA"], 1, 2) - 8 == 524_288
    assert round(ns["kv_bytes"](ns["OPT_66B"], 512, 2) / 2**30, 3) == 1.125


def test_appetites():
    ns = load("s01_appetites.py", "\nCASES = ")
    flops, nbytes = ns["appetite"](ns["LLAMA"], 1024, 1, 0, 2)
    assert flops / nbytes > 6 * ns["RIDGE"]
    flops, nbytes = ns["appetite"](ns["LLAMA"], 1, 64, 1024, 2)
    assert flops / nbytes < ns["RIDGE"] / 5


@pytest.fixture(scope="module")
def s11():
    return load("s11_two_designs.py", '\nprint("two processes', replace=[
        ("SECONDS, SLOTS, PORT = 40.0, 8, 30134", "SECONDS, SLOTS, PORT = 3.0, 8, 30635")])


def test_arrivals_reassemble_split_messages(s11):
    head, (L, H, D) = s11["HEAD"], (s11["L"], s11["H"], s11["D"])
    kv = [torch.randn(2, L, H, n, D) for n in (3, 5)]
    data = b"".join(head.pack(i, k.shape[3], 7 + i, 0.5) + k.numpy().tobytes() for i, k in enumerate(kv))
    a, b = socket.socketpair()
    b.setblocking(False)
    buffer, got = bytearray(), []
    for piece in (data[:100], data[100:len(data) - 9], data[len(data) - 9:]):
        a.sendall(piece)
        got += list(s11["arrivals"](b, buffer))
    assert [(i, first) for i, first, _, _ in got] == [(0, 7), (1, 8)] and not buffer
    assert all(torch.equal(g[3], k) for g, k in zip(got, kv, strict=True))
    assert struct.calcsize("<iiid") == head.size == 20


def test_split_serves_every_request(s11):
    records = s11["split"]()
    assert len(records) == len(s11["TRACE"]) and all(len(r.times) == r.output for r in records)
    assert all(r.first >= r.arrival for r in records)


def test_without_admission_a_full_pool_raises():
    ns = load("s10_trace_split.py", "\nrecords = split()", replace=[
        ("SECONDS, SLOTS, PORT = 40.0, 8, 30134", "SECONDS, SLOTS, PORT = 3.0, 1, 30636")])
    with pytest.raises(RuntimeError, match="decode pool full"):
        ns["split"]()


def test_simulator_charges_the_transfer_to_the_second_token():
    ns = load("s12_sim_public.py", '\nprint("4 GPUs')
    trace = [Request(0.0, 1024, 8)]
    fast, slow = (ns["split"](trace, 1, 1, link)[0] for link in (1e15, 25e9 / 8))
    move = 1024 * ns["KV_PER_TOKEN"] * (1 / (25e9 / 8) - 1 / 1e15)
    assert fast.first == slow.first == pytest.approx(ns["GPU"].prefill(1024))
    assert (slow.times[1] - slow.times[0]) - (fast.times[1] - fast.times[0]) == pytest.approx(move)
    assert ns["DecodeOnly"](1, 1).prefill(10_000) == 0.0
    co = ns["colocated"](trace, 1)[0]
    assert co.first == pytest.approx(ns["GPU"].prefill(1024)) and len(co.times) == 8
