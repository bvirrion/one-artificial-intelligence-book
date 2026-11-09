"""Exercise 1: where the tokens of the multi-turn dataset go."""
from lab.chat import SPECIALS, load_tokenizer
from lab.conversations import RULES, make_conversations, render


def main() -> dict:
    tok = load_tokenizer()
    convs = make_conversations(tok, 3000, seed=101, turns=[1, 2, 3])
    total = trained = system = ends = 0
    for c in convs:
        ids, mask = render(tok, c)
        total += len(ids)
        trained += sum(mask)
        ends += sum(m and t == SPECIALS["end"] for t, m in zip(ids, mask, strict=True))
        system += len(tok.encode(c.system)) + 2 if c.system else 0
    out = {"system_share": system / total, "trained_share": trained / total, "end_share_of_trained": ends / trained,
           "system_tokens": {r: len(tok.encode(p)) + 2 for r, (p, _) in RULES.items()}}
    print(f"system prompts: {out['system_share']:.3f} of all tokens; trained: {out['trained_share']:.3f}")
    print(f"end tokens: {out['end_share_of_trained']:.3f} of the trained tokens")
    print("tokens per system message (role, text, end):", out["system_tokens"])
    return out


if __name__ == "__main__":
    main()
