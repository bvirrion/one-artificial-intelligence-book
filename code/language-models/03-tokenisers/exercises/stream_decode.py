"""Exercise 6: print tokens as they arrive, without ever showing half a character."""
import codecs

from lab.tokenizer import Tokenizer

tok = Tokenizer([(99, 97), (256, 102)])
ids = tok.encode("caf\u00e9 au lait")
decoder = codecs.getincrementaldecoder("utf8")()
for i in ids:
    print(f"{i:4d} {tok.vocab[i]!r:10} -> {ascii(decoder.decode(tok.vocab[i]))}")
print(ascii(decoder.decode(b"", final=True)), "at the end")
