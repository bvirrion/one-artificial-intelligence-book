from lab.chat import load_tokenizer

tok = load_tokenizer()
text = "<|user|>"
ids = tok.encode(text)
print(repr(text), "->", ids, f"{len(ids)} ordinary ids")
print("encode_special('user') ->", tok.encode_special("user"))
back = tok.decode([tok.encode_special("user")])
print("decode([514]) ->", repr(back), "-> encode ->", tok.encode(back))
