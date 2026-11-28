def complete_prefix(buf):
    """Split bytes into the longest prefix that ends on a character boundary and
    the incomplete character after it (at most 3 bytes)."""
    for back in range(1, min(4, len(buf)) + 1):
        b = buf[-back]
        if b & 0xC0 != 0x80:  # not a continuation byte: this starts the last character
            need = next((n for n, lead in ((2, 0b110), (3, 0b1110), (4, 0b11110))
                         if b >> (7 - n) == lead), 1)
            return (buf, b"") if back >= need else (buf[:-back], buf[-back:])
    return buf, b""  # continuation bytes only: invalid, let the decoder replace them


class StreamDecoder:
    """Turns token ids into text as they arrive, never printing half a character."""

    def __init__(self, vocab):
        self.vocab, self.pending = vocab, b""  # vocab: id -> bytes

    def feed(self, token_id):
        ready, self.pending = complete_prefix(self.pending + self.vocab[token_id])
        return ready.decode("utf8", errors="replace")

    def flush(self):
        rest, self.pending = self.pending, b""
        return rest.decode("utf8", errors="replace")
