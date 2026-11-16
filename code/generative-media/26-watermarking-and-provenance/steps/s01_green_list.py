"""The key's green lists, and the same 100 prompts continued by the base model with and without
the mark: the share of green tokens in each."""
from lab.chat import load_tokenizer
from mark import DELTA, green_table, texts

if __name__ == "__main__":
    table, tok = green_table(), load_tokenizer()
    print(f"vocabulary {table.shape[0]}, green after each token {int(table[0].sum())}")
    common = int((table[0] & table[1]).sum())
    print(f"green after token 0 and after token 1: {common} in common")
    for name, label in (("plain", "plain"), ("marked", f"marked, delta {DELTA}")):
        text = texts(name)[0][:, :200]
        green = table[text[:, :-1], text[:, 1:]].float().mean()
        words = tok.decode(text[0, :20].tolist())
        print(f"{label:<17} green share {100 * green:5.1f}%   {words!r}")
