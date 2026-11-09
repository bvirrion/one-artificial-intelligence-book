import json
import socket
import threading
import time

PORT = 30192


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


def respond(conn, status, payload):  # one complete response: its length is known first
    body = json.dumps(payload).encode()
    conn.sendall(f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
                 f"Content-Length: {len(body)}\r\n\r\n".encode() + body)


def serve(listener, handle):  # a thread for each connection, one request on each
    def one(conn):
        with conn:
            handle(conn, *read_request(conn))

    while True:
        threading.Thread(target=one, args=(listener.accept()[0],)).start()


def complete(conn, method, path, headers, body):
    prompt = json.loads(body)["prompt"]
    respond(conn, "200 OK", {"text": prompt.upper(), "usage": {"prompt_chars": len(prompt)}})



def send_chunk(conn, data):  # a chunk: its size in hex, its bytes; written as they come
    conn.send(f"{len(data):x}\r\n".encode())
    conn.send(data)
    conn.send(b"\r\n")


def stream(conn, method, path, headers, body):  # one chunk a word, 5 ms apart, then the end
    conn.send(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
              b"Transfer-Encoding: chunked\r\n\r\n")
    for word in json.loads(body)["prompt"].split(" "):
        send_chunk(conn, word.encode() + b" ")
        time.sleep(0.005)
    conn.send(b"0\r\n\r\n")  # a chunk of size 0 ends the body


if __name__ == "__main__":
    listener = socket.create_server(("127.0.0.1", PORT))
    threading.Thread(target=serve, args=(listener, stream), daemon=True).start()
    request = json.dumps({"prompt": "the cat sat on the mat"}).encode()
    with socket.create_connection(("127.0.0.1", PORT)) as client:
        client.sendall(b"POST /v1/stream HTTP/1.1\r\nHost: localhost\r\n"
                       b"Content-Length: %d\r\n\r\n%s" % (len(request), request))
        print(client.makefile("rb").read().decode().replace("\r\n", "\\r\\n\n"))
