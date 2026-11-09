from lab.tokenizer import Tokenizer

tok = Tokenizer([(99, 97), (256, 102)])
ids = tok.encode("caf\u00e9")
print(ids, [tok.vocab[i] for i in ids])
print(ascii(tok.decode(ids)), "is the whole word: correct, as the bytes are joined first")
print(ascii("".join(tok.token_text(i) for i in ids)), "is each token decoded on its own: wrong")
print(tok.vocab[ids[1]].decode("utf8"))
