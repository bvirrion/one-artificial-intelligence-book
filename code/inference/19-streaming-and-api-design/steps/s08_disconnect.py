import http.client
import json
import runpy
import socket
import threading
import time
from pathlib import Path

from lab.chat import load_tokenizer
from lab.engine_ctl import Engine

PORT, ENGINE = 30192, 30190  # the gateway; the engine of chapter 16 (its router on 30191)
TOK, SENT = load_tokenizer(), []  # SENT: the events each request's gateway thread sent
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


def generate(ids, max_tokens):  # the router of chapter 16: a line in, then a token id a line
    with socket.create_connection(("127.0.0.1", ENGINE + 1)) as up:
        up.sendall(f"0 {max_tokens} {' '.join(map(str, ids))}\n".encode())
        for line in up.makefile():
            if line == "end\n":
                return
            yield int(line)


def sse(conn, method, path, headers, body):  # each token's text as an event, then [DONE]
    request, detok, sent = json.loads(body), Detokenizer(), 0
    tokens = generate(TOK.encode(request["prompt"]), request["max_tokens"])
    try:
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                     b"Transfer-Encoding: chunked\r\n\r\n")
        for token in tokens:
            if text := detok.feed(token):  # whole characters only
                send_chunk(conn, b"data: " + json.dumps({"text": text}).encode() + b"\n\n")
                sent += 1
        send_chunk(conn, b"data: [DONE]\n\n")
        send_chunk(conn, b"")
    except OSError:  # the client has gone: stop reading the router, close its socket
        tokens.close()
    SENT.append(sent)


def events(response):  # the client: lines in, an event's data out at each blank line
    data = []
    for line in response:
        line = line.decode().removesuffix("\n")
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:  # a line with no colon names a field of no value: skipped
            yield "\n".join(data)
            data = []


def ask(prompt, max_tokens, leave=None):  # leave: close the connection after that many events
    client, got = http.client.HTTPConnection("127.0.0.1", PORT), []
    client.request("POST", "/v1/completions", json.dumps({"prompt": prompt,
                   "max_tokens": max_tokens, "stream": True}))
    for e in events(client.getresponse()):
        if e == "[DONE]" or len(got) == leave:
            break
        got.append(json.loads(e)["text"])
    client.close()  # the user closes the tab
    return got


if __name__ == "__main__":
    listener = socket.create_server(("127.0.0.1", PORT))
    threading.Thread(target=serve, args=(listener, sse), daemon=True).start()
    with Engine(tier="base", port=ENGINE) as engine:
        for leave in (None, 5):
            before = engine.stats()["tokens"]
            got = ask("The cat sat on the mat.", 100, leave)
            time.sleep(0.5)
            while engine.stats()["running"]:  # until the worker has finished with it
                time.sleep(0.01)
            print(f"the client read {len(got):3} events; the gateway sent {SENT[-1]:3}; "
                  f"the worker computed {engine.stats()['tokens'] - before:.0f} tokens")
