from suites import load
from versions import VERSIONS, adapter

for v in VERSIONS:
    for s in ("tasks", "likelihood"):
        m = adapter(v, s)
        print(f"{v:<6} {s:<11} {type(m).__name__:<10} id {m.id}")
for s in ("tasks", "free-form", "likelihood"):
    suite = load(s)
    for v in VERSIONS:
        replies = adapter(v, s).respond(suite.requests()[:3], suite.decoding)
        print(f"{s:<11} {v:<6}", [getattr(r, "text", r) for r in replies])
try:
    adapter("A", "tasks").respond([[{"role": "user", "content": "Plural of fox"}]], None)
except KeyError as e:
    print("A, asked a request not in its recording:", type(e).__name__, e.args[0][:24])
