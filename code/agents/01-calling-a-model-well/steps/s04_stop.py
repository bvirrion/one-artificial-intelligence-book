from lab.llm import AssistantBackend, Client, Request

client = Client(AssistantBackend("base"))  # ASSISTANT (Book 9's, on BASE)
messages = [
    {"role": "system", "content": "End with a period."},
    {"role": "user", "content": "Repeat: river"},
]

for stop in ((), (".",), ("e",)):
    r = client.complete(Request(messages, max_tokens=8, stop=stop))
    print(f"stop={stop!s:8} -> text {r.text!r:10} stop reason {r.stop_reason:5} "
          f"output tokens {r.usage.output_tokens}")
