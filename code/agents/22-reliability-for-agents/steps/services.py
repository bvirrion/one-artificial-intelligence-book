"""A STAND-IN payment and mail service, generated and seeded here: no real money moves and no
mail is sent. Every effect goes in a log; a reply can be lost after its effect is done."""
import random


class Lost(Exception):
    """The connection dropped: the caller cannot tell whether the effect happened."""


class Service:
    def __init__(self, p_lost=0.0, seed=0, keys=True, lose=(), clock=None):
        self.p_lost, self.seed, self.keys = p_lost, seed, keys  # keys: does it honour them?
        self.lose, self.clock = set(lose), clock  # request numbers whose reply is lost
        self.effects = []  # (kind, who, what), in the order they happened
        self.saved = {}  # idempotency key -> (arguments, reply)
        self.n = 0  # requests received

    def request(self, kind, who, what, key=None):
        self.n += 1
        if self.keys and key is not None and key in self.saved:
            args, reply = self.saved[key]  # the first execution's reply, nothing done again
            if args != (kind, who, what):
                raise ValueError(f"key {key} reused with other arguments")
        else:
            self.effects.append((kind, who, what))
            reply = f"{kind} no. {len(self.effects)}: {who} {what}"
            if self.keys and key is not None:
                self.saved[key] = ((kind, who, what), reply)
        if self.clock:
            self.clock.sleep(0.4 if kind == "charge" else 0.2)  # the service's own time
        draw = random.Random(f"{self.seed}:{self.n}").random()
        if self.n in self.lose or draw < self.p_lost:
            if self.clock:
                self.clock.sleep(10.0)  # the caller waits out its timeout
            raise Lost(f"{kind} for {who}: no reply")  # what was done is done all the same
        return reply

    def count(self, kind, who):
        return sum(e[0] == kind and e[1] == who for e in self.effects)

    def duplicates(self):
        """Effects done more than once: every copy after the first."""
        return len(self.effects) - len(set(self.effects))
