from lab.chat import load_tokenizer
from lab.llm import AssistantBackend, Client, Request, Usage, price
from lab.tasks import make_tasks

tok = load_tokenizer()
client = Client(AssistantBackend("base"))  # ASSISTANT (Book 9's, on BASE)
TABLE = {"input": 3.00, "output": 15.00}  # INVENTED prices per million tokens
tasks = make_tasks(300, seed=1)

for system in (None, "Put the answer in brackets."):
    head = [{"role": "system", "content": system}] if system else []
    requests = [Request(head + [{"role": "user", "content": t.prompt}], 12) for t in tasks]
    counted = sum(len(tok.render(r.messages, open_reply=True)) for r in requests)
    used = [client.complete(r).usage for r in requests]
    total = Usage(sum(u.input_tokens for u in used), sum(u.output_tokens for u in used))
    ceiling = Usage(counted, 12 * len(requests))  # what max_tokens allows
    print(f"system {system!r}")
    print(f"  counted before sending: {counted} input tokens")
    print(f"  usage: {total.input_tokens} input, {total.output_tokens} output")
    share = price(Usage(total.input_tokens), TABLE) / price(total, TABLE)
    print(f"  cost {price(total, TABLE):.6f}; at most {price(ceiling, TABLE):.6f}; "
          f"input's share {share:.0%}")
