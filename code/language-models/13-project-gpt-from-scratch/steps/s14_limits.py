import torch
from lab.base_model import base_model
from lab.sampling import generate

model, tok = base_model("base")
model.eval()
questions = ["What is the boiling point of water?", "What does a catalyst do?", "What is a prime number?",
             "Q: How many legs does an insect have?\nA:", "Q: What is the capital of France?\nA:"]
# sums as the corpus writes them, in LaTeX
sums = [("$2 + 3 =", 5), ("$7 + 8 =", 15), ("$12 + 30 =", 42), ("$6 \\times 7 =", 42), ("$100 - 1 =", 99)]
for prompt in questions + [p for p, _ in sums]:
    ids = torch.tensor([tok.encode(prompt)])
    reply = tok.decode(generate(model, ids, 24, temperature=0)[0, ids.shape[1]:].tolist())
    line = " ".join(reply.split())[:64]
    print(f"{' '.join(prompt.split()):40s} -> {line}")
right = 0
for prompt, answer in sums:
    ids = torch.tensor([tok.encode(prompt)])
    reply = tok.decode(generate(model, ids, 6, temperature=0)[0, ids.shape[1]:].tolist())
    right += reply.split()[0].strip("$.,") == str(answer)
print(f"sums answered with the right number first: {right} of {len(sums)}")
