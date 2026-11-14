from lab.llm import APIError, AssistantBackend, Client, Request, SimClock

model = AssistantBackend("base")  # ASSISTANT (Book 9's, on BASE)
too_long = Request([{"role": "user", "content": "Repeat: river " * 40}], 12)

clock, attempts = SimClock(), 0
while attempts < 20:  # this step's own limit; the loop it stands for has none
    attempts += 1
    try:
        model.complete(too_long)
        break
    except APIError as e:
        error = e
        clock.sleep(min(8.0, 0.5 * 2**attempts))
print(f"retry everything: {attempts} attempts in {clock.now():.0f} s, and still")
print(f"  {error}")

client = Client(model, clock=SimClock())
try:
    client.complete(too_long)
except APIError as e:
    print(f"Client: {client.stats.attempts} attempt, retryable={e.retryable}")

for status in (400, 401, 404, 408, 429, 500, 503):
    print(f"  {status}: retryable={APIError(status).retryable}")
