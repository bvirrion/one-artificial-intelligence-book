import socket
import threading
import time

import numpy as np

PORT, N = 30193, 50


def pair(nodelay, serve):  # a server thread running serve(conn), and a client connected to it
    listener = socket.create_server(("127.0.0.1", PORT))

    def server():
        conn = listener.accept()[0]
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, nodelay)
        with conn:
            serve(conn)

    threading.Thread(target=server).start()
    client = socket.create_connection(("127.0.0.1", PORT))
    client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, nodelay)
    listener.close()
    return client


def stream(conn):  # 200 chunks, 5 ms apart, each in three small writes as in step 2
    for _ in range(200):
        conn.send(b"5\r\n"), conn.send(b"word "), conn.send(b"\r\n")
        time.sleep(0.005)


def answer(conn):  # N requests on one connection, each answered once its body has come
    for _ in range(N):
        data = b""
        while not data.endswith(b"}"):
            data += conn.recv(4096)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")


for nodelay in (0, 1):
    client, data, ends = pair(nodelay, stream), b"", []
    while chunk := client.recv(4096):  # the time each chunk is complete
        data += chunk
        ends += [time.perf_counter()] * (data.count(b"word \r\n") - len(ends))
    gaps = 1000 * np.diff(ends)
    client, waits = pair(nodelay, answer), []
    for _ in range(N):  # the head and the body in two writes, as a simple client does
        start = time.perf_counter()
        client.send(b"POST / HTTP/1.1\r\nContent-Length: 13\r\n\r\n")
        client.send(b'{"prompt": 1}')
        while not client.recv(4096).endswith(b"ok"):
            pass
        waits.append(1000 * (time.perf_counter() - start))
    client.close()
    print(f"TCP_NODELAY {nodelay}: a chunk sent every 5 ms arrives every "
          f"{np.median(gaps):4.1f} ms (p50), max {gaps.max():4.1f}")
    print(f"               a request in two writes is answered in "
          f"{np.median(waits):5.2f} ms (p50), max {max(waits):4.1f}")
