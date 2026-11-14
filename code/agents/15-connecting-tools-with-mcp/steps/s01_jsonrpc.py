from lab.mcp_lite import RpcError, decode, encode, error, notification, request, result

messages = [request(1, "subtract", {"minuend": 42, "subtrahend": 23}),
            result(1, {"difference": 19}),
            request(2, "divide", {"by": 0}),
            error(2, -32602, "by must not be 0"),
            notification("log", {"text": "two\nlines"})]
print("bytes  line")
for message in messages:
    line = encode(message)
    assert decode(line) == message and line.count("\n") == 1
    print(f"{len(line.encode()):5}  {line}", end="")

for bad in ('{"jsonrpc": "2.0", "id": 3,', "debug: subtract 42 23"):
    try:
        decode(bad)
    except RpcError as e:
        print(e.code, e.message)
        print("      in", e.data["line"])
