from lab.chat import load_tokenizer

TOK = load_tokenizer()
TEXT = "Le café est prêt."  # é and ê are two bytes each in UTF-8

ids = TOK.encode(TEXT)
print(f"{len(TEXT)} characters, {len(TEXT.encode())} bytes, {len(ids)} tokens:")
print("  ids:  ", *ids)
print("  bytes:", "|".join(repr(TOK.vocab[t])[2:-1] for t in ids))
print("streamed one token at a time: ", end="")
for t in ids:  # each token's bytes decoded alone, as a stream that sends text would
    print(TOK.vocab[t].decode("utf8"), end="|")
