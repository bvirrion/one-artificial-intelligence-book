"""Bytes a token costs on each hop of the engine, as text and as a 4-byte integer, for s10's trace."""
from lab.trace import chat_trace, prompt_tokens

trace = chat_trace(40.0, 4.0, seed=3)
ids = range(512)  # an output token is one of the 512 ids the engine may write
digits = sum(len(str(i)) for i in ids) / len(ids)
rid = sum(len(str(i + 1)) for i in range(len(trace))) / len(trace)  # the router numbers requests from 1
asked = sum(len(f"0 {r.output} {' '.join(map(str, prompt_tokens(r)))}\n") for r in trace)
prompt = sum(r.prompt for r in trace)
print(f"a request, client to router: {asked / prompt:.2f} bytes per prompt token as text, 4 as int32")
print(f"a token, worker to router: {rid + 1 + digits + 1:.2f} bytes (id, space, token, newline); client side: "
      f"{digits + 1:.2f}")
out = sum(r.output for r in trace)
print(f"the whole trace: {asked / 1e6:.2f} MB of requests, {out * (rid + digits + 2) / 1e6:.2f} MB of tokens "
      f"to the router, {out} tokens")
