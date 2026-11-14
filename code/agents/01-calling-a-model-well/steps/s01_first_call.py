from lab.llm import AssistantBackend, Client, Request

client = Client(AssistantBackend("base"))  # ASSISTANT (Book 9's, on BASE)
messages = [
    {"role": "system", "content": "Put the answer in brackets."},
    {"role": "user", "content": "Larger: 7 or 9"},
]
response = client.complete(Request(messages, max_tokens=8))

print("text:       ", repr(response.text))
print("stop reason:", response.stop_reason)
print("usage:      ", response.usage)
print("model:      ", response.model, "| attempts:", response.attempts)
