"""Three mutants of lab.harness for ch. 8's acceptance test, each planted in memory and undone
by the function it returns. The file on disk is never changed."""
from lab import harness as h
from lab.evalstats import paired_diff


def stale_cache():  # the cache key loses the weights: a lab model's id is its name
    real = h.LabModel.__init__

    def init(self, model, tok, name, batch=64):
        real(self, model, tok, name, batch)
        self.id = name
    h.LabModel.__init__ = init
    return lambda: setattr(h.LabModel, "__init__", real)


def blind_fingerprint():  # the suite fingerprint loses the grader
    real = h.Suite.fingerprint
    h.Suite.fingerprint = lambda self: real(self.replace(grader=h.exact()))
    return lambda: setattr(h.Suite, "fingerprint", real)


def by_position():  # compare pairs the i-th score of each run, whatever its item
    real = h.Results.compare

    def compare(self, other, metric="score", level=0.95):
        if self.config["suite_fp"] != other.config["suite_fp"]:  # this check is kept
            raise ValueError("cannot compare: different suites")
        a, b = list(self.per_item(metric).values()), list(other.per_item(metric).values())
        n = min(len(a), len(b))
        return h.Diff(self.name, other.name, n, paired_diff(b[:n], a[:n]), None)
    h.Results.compare = compare
    return lambda: setattr(h.Results, "compare", real)


MUTANTS = (stale_cache, blind_fingerprint, by_position)
