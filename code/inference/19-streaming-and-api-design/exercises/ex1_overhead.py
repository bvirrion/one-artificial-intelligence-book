"""Exercise 1: the bytes on the wire for one token's event, as step 10's gateway writes it, against the token's own
bytes, for four tokens of BASE's tokeniser."""
import json

from lab.chat import load_tokenizer

TOK = load_tokenizer()
print("token      text bytes  event bytes  chunk bytes  ratio")
for text in (" the", " p", "\n\n", "ation"):
    (token,) = TOK.encode(text)
    event = b"data: " + json.dumps({"text": text}).encode() + b"\n\n"
    chunk = f"{len(event):x}\r\n".encode() + event + b"\r\n"
    print(f"{text!r:10} {len(TOK.vocab[token]):10}  {len(event):11}  {len(chunk):11}  "
          f"{len(chunk) / len(TOK.vocab[token]):5.1f}")
