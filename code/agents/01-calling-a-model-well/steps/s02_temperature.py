from lab.llm import AssistantBackend, Client, Request

client = Client(AssistantBackend("base"))  # ASSISTANT (Book 9's, on BASE)
messages = [{"role": "user", "content": "Plural of tower"}]

for temperature in (0.0, 1.0):
    replies = [client.complete(Request(messages, 8, temperature, seed=s)).text
               for s in range(6)]
    print(f"temperature {temperature}: {replies}")

again = client.complete(Request(messages, 8, 1.0, seed=3)).text
print("seed 3 again at temperature 1.0:", repr(again))
