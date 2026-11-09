text = "The light of the star, the light of the sun."
ids = list(text.encode("utf8"))
print(len(text), "characters,", len(ids), "bytes")
print(ids[:12])
print(bytes(ids[:3]), "decodes to", repr(bytes(ids[:3]).decode("utf8")))
print("cafe with an accent:", list("caf\u00e9".encode("utf8")))
