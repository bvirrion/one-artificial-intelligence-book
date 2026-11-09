import http.client
import json
import runpy
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path

from lab.chat import load_tokenizer
from lab.engine_ctl import Engine

PORT, ENGINE = 30192, 30190  # the gateway; the engine of chapter 16 (its router on 30191)
TOK, SENT = load_tokenizer(), []  # SENT: the events each request's gateway thread sent
STORE = {}  # an idempotency key: the events of its answer, and whether it is complete
Detokenizer = runpy.run_path(str(Path(__file__).parent / "s07_detok.py"))["Detokenizer"]


def read_request(conn):  # the request line, the headers, and a body of Content-Length bytes
    data = b""
    while b"\r\n\r\n" not in data:
        data += conn.recv(4096)
    head, body = data.split(b"\r\n\r\n", 1)
    lines = head.decode("latin-1").split("\r\n")
    method, path, _version = lines[0].split(" ")
    headers = {k.lower(): v.strip() for k, v in (line.split(":", 1) for line in lines[1:])}
    while len(body) < int(headers.get("content-length", 0)):
        body += conn.recv(4096)
    return method, path, headers, body


def serve(listener, handle):  # a thread for each connection, one request on each
    def one(conn):
        with conn:
            handle(conn, *read_request(conn))

    while True:
        threading.Thread(target=one, args=(listener.accept()[0],)).start()


def send_chunk(conn, data):  # one write a chunk, the lesson of step 3
    conn.sendall(f"{len(data):x}\r\n".encode() + data + b"\r\n")


def generate(ids, max_tokens, usage):  # send(True) cancels; the end line fills usage
    with socket.create_connection(("127.0.0.1", ENGINE + 1)) as up:
        up.sendall(f"0 {max_tokens} {' '.join(map(str, ids))}\n".encode())
        for line in up.makefile():
            if line.startswith("end"):  # "end prompt cached output"
                prompt, cached, output = map(int, line.split()[1:])
                usage.update(prompt=prompt, cached=cached, output=output)
                return
            if (yield int(line)):
                up.shutdown(socket.SHUT_WR)  # the router reads an end: it cancels


def sse(conn, method, path, headers, body):  # each token's text as an event, then [DONE]
    key, events = headers.get("idempotency-key"), []
    if key in STORE:  # a retry: the answer generated once, sent again, billed once
        STORE[key]["done"].wait()
        return replay(conn, STORE[key]["events"])
    if key:
        STORE[key] = {"events": events, "done": threading.Event()}
    request, detok, sent, usage = json.loads(body), Detokenizer(), 0, {}
    tokens = generate(TOK.encode(request["prompt"]), request["max_tokens"], usage)
    try:
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                     b"Transfer-Encoding: chunked\r\n\r\n")
        for token in tokens:
            if text := detok.feed(token):  # whole characters only
                events.append(b"data: " + json.dumps({"text": text}).encode() + b"\n\n")
                send_chunk(conn, events[-1])
                sent += 1
        send_chunk(conn, b"data: [DONE]\n\n")
        send_chunk(conn, b"")
    except OSError:  # gone: with no key, cancel; with one, finish for the retry to come
        if not key:
            tokens.send(True)
        for token in tokens:
            if key and (text := detok.feed(token)):
                events.append(b"data: " + json.dumps({"text": text}).encode() + b"\n\n")
    if key:
        STORE[key]["done"].set()
    SENT.append((sent, usage))


def replay(conn, events):  # a stored answer, as one stream
    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                 b"Transfer-Encoding: chunked\r\n\r\n")
    for event in [*events, b"data: [DONE]\n\n", b""]:
        send_chunk(conn, event)


def events(response):  # the client: lines in, an event's data out at each blank line
    data = []
    for line in response:
        line = line.decode().removesuffix("\n")
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:  # a line with no colon names a field of no value: skipped
            yield "\n".join(data)
            data = []


def ask(prompt, max_tokens, leave=None, key=None):  # leave: close after that many events
    client, got = http.client.HTTPConnection("127.0.0.1", PORT), []
    client.request("POST", "/v1/completions", json.dumps({"prompt": prompt,
                   "max_tokens": max_tokens, "stream": True}),
                   {"Idempotency-Key": key} if key else {})
    for e in events(client.getresponse()):
        if e == "[DONE]" or len(got) == leave:
            break
        got.append(json.loads(e)["text"])
    client.close()  # the user closes the tab
    return got


if __name__ == "__main__":
    listener = socket.create_server(("127.0.0.1", PORT))
    threading.Thread(target=serve, args=(listener, sse), daemon=True).start()
    source = Path(tempfile.mkdtemp())  # step 9's worker and router, under the names they need
    shutil.copy(Path(__file__).parent / "s09_worker.cpp", source / "worker.cpp")
    shutil.copy(Path(__file__).parent / "s09_router.rs", source / "router.rs")
    with Engine(tier="base", port=ENGINE, source=source) as engine:
        for key in (None, "7f3c9a"):  # the connection drops after 5 events; a retry
            SENT.clear()
            first = ask("The cat sat on the mat.", 100, leave=5, key=key)
            second = ask("The cat sat on the mat.", 100, key=key)
            time.sleep(0.5)
            print(f"key {key}: the user got {len(first)} events, then {len(second)} on the "
                  f"retry; billed {[usage['output'] for _, usage in SENT]} output tokens")
    shutil.rmtree(source)
