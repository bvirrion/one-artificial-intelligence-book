import codecs

from lab.chat import load_tokenizer

TOK = load_tokenizer()
TEXT = "Le café est prêt."  # é and ê are two bytes each in UTF-8

class Detokenizer:  # token ids in, text that is safe to show out
    def __init__(self, stop=None):
        self.decoder = codecs.getincrementaldecoder("utf8")()  # holds a split character
        self.stop, self.held, self.stopped = stop, "", False

    def feed(self, token):
        self.held += self.decoder.decode(TOK.vocab[token])
        if self.stop and self.stop in self.held:  # the stop string: release what precedes it
            out, self.held, self.stopped = self.held[:self.held.index(self.stop)], "", True
            return out
        keep = next((k for k in range(len(self.stop or ""), 0, -1)  # could start the stop
                     if self.held.endswith(self.stop[:k])), 0)
        out, self.held = self.held[:len(self.held) - keep], self.held[len(self.held) - keep:]
        return out


if __name__ == "__main__":
    ids, detok = TOK.encode(TEXT), Detokenizer()
    print("streamed with a buffer:", "|".join(detok.feed(t) for t in ids))
    REPLY = "An interval is a point of a periodic market"
    ids = TOK.encode(REPLY)
    for stop in (None, " point"):  # a stop string over four tokens:  p, o, in, t
        detok, shown = Detokenizer(stop), []
        for t in ids:
            if not detok.stopped:
                shown.append(detok.feed(t))
        print(f"stop {stop!r:8}: shown {'|'.join(shown)!r}")
