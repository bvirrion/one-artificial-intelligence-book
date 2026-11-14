from poly import HELD, nats, poly

model, tok = poly("English")                  # the tokeniser was trained on English alone
loss = {}
for lang, paragraphs in HELD.items():
    total, count = map(sum, zip(*(nats(model, tok, p) for p in paragraphs), strict=True))
    loss[lang] = total / count
print("loss per token, nats: " + "  ".join(f"{k} {v:.2f}" for k, v in loss.items()))
print("best first:", " ".join(sorted(loss, key=loss.get)))
