from lab.chat import load_tokenizer
from lab.context import agent_session
from lab.llm import APIError, Client, Request, StandInBackend

tok = load_tokenizer()  # the chat tokeniser of Books 5 and 9
session = agent_session(seed=1)  # GENERATED: 40 turns over the corpus, seeded
WINDOW, REPLY = 8192, 256  # an assumed window, and room kept for the reply
BUDGET = WINDOW - REPLY


def server(req, rng):
    """STAND-IN API: it refuses a request that leaves less than max_tokens in its window."""
    n = len(tok.render(req.messages, open_reply=True))
    if n + req.max_tokens > WINDOW:
        raise APIError(400, f"prompt is {n} tokens; {WINDOW} minus max_tokens "
                            f"{req.max_tokens} leaves {WINDOW - req.max_tokens}")
    return 'read_doc(doc="...", part=1)'


client = Client(StandInBackend(server, {"window": WINDOW}))
for turn in range(1, session.turns + 1):
    messages = [it.message() for s in session.sections(turn) for it in s.items]
    if turn % 5 == 0:
        print(f"turn {turn}: {len(tok.render(messages, open_reply=True))} tokens")
    client.complete(Request(messages, max_tokens=REPLY))
