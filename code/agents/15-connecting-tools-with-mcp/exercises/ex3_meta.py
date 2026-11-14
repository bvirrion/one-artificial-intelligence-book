"""Exercise 3: the bytes of _meta in each request, against the rest of the message, over the
chapter's agent run; and what of it reaches the model's context."""
import sys
from pathlib import Path

from lab.agent import count_tokens, run_agent
from lab.mcp_lite import StdioClient, encode, remote_tools
from lab.tools import ToolRegistry

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from notes_agent import NotesAgent  # noqa: E402

sent = []
with StdioClient([sys.executable, "server.py"], cwd=STEPS) as client:
    send = client.send
    client.send = lambda m: (sent.append(m), send(m))[1]  # keep a copy of each request
    task = "Which base run at learning rate 1e-3 has the lowest final loss?"
    tr = run_agent(NotesAgent(slip=0.3, seed=2), ToolRegistry(remote_tools(client)), task)
whole = sum(len(encode(m).encode()) for m in sent)
meta = sum(len(encode(m["params"]["_meta"]).encode()) - 1 for m in sent)
print(f"{len(sent)} requests, {whole:,} bytes, of which _meta {meta:,} ({meta / whole:.0%})")
print(f"one tools/call: {len(encode(sent[1]).encode())} bytes, "
      f"_meta {len(encode(sent[1]['params']['_meta']).encode()) - 1}")
print(f"the model's context: {sum(count_tokens(m['content']) for m in tr.messages)} tokens "
      f"of messages, none of them protocol")
