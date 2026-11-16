"""What the mark costs: the base model's own loss on its plain and marked texts (the first 112
tokens), for three strengths, and the z-score each strength gives at 112 tokens."""
from mark import green_table, model, nll, prompts, texts, z_score

if __name__ == "__main__":
    base, start, table = model(), prompts(), green_table()
    for name in ("plain", "delta-1", "marked", "delta-4"):
        text = texts(name)[0][:, :112]
        loss = nll(base, start, text)
        print(f"{name:<8} loss under the plain model {loss:.3f} nats a token,"
              f"  mean z {z_score(text, table).mean():5.2f}")
