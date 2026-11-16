"""Back-of-the-envelope numbers that carry their units (chapter 27).

q(86_400, "s") is a quantity; multiplying and dividing combine units, adding or
comparing quantities with different dimensions raises UnitError, and .to("req/s")
reads a quantity in any unit of the same dimension. A plain float has no unit and
no way to say it was meant in milliseconds.
"""
from dataclasses import dataclass

BASE = {"s": ("s", 1.0), "ms": ("s", 1e-3), "us": ("s", 1e-6), "min": ("s", 60.0),
        "h": ("s", 3600.0), "day": ("s", 86_400.0), "month": ("s", 30 * 86_400.0),
        "B": ("B", 1.0), "KB": ("B", 1e3), "MB": ("B", 1e6), "GB": ("B", 1e9),
        "TB": ("B", 1e12), "usd": ("usd", 1.0)}  # any other word counts things


class UnitError(TypeError):
    pass


def parse(unit):
    """'req/s' -> (1.0, {'req': 1, 's': -1}); 'GB*month' and 'B/item' likewise."""
    scale, dims = 1.0, {}
    top, _, bottom = unit.partition("/")
    for sign, part in ((1, top), (-1, bottom)):
        for word in filter(None, part.split("*")):
            base, factor = BASE.get(word, (word, 1.0))
            scale *= factor**sign
            dims[base] = dims.get(base, 0) + sign
    return scale, {k: v for k, v in dims.items() if v}


@dataclass(frozen=True)
class Q:
    value: float  # in base units: seconds, bytes, dollars, counts
    dims: tuple

    def __mul__(self, other):
        other = other if isinstance(other, Q) else Q(other, ())
        dims = dict(self.dims)
        for k, v in other.dims:
            dims[k] = dims.get(k, 0) + v
        return Q(self.value * other.value, tuple(sorted((k, v) for k, v in dims.items()
                                                        if v)))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = other if isinstance(other, Q) else Q(other, ())
        return self * Q(1 / other.value, tuple((k, -v) for k, v in other.dims))

    def _same(self, other):
        if not isinstance(other, Q) or self.dims != other.dims:
            theirs = dict(other.dims) if isinstance(other, Q) else "a number"
            raise UnitError(f"{dict(self.dims)} against {theirs}")

    def __add__(self, other):
        self._same(other)
        return Q(self.value + other.value, self.dims)

    def __lt__(self, other):
        self._same(other)
        return self.value < other.value

    def to(self, unit):
        """The quantity's value in `unit`, which must have the same dimensions."""
        scale, dims = parse(unit)
        self._same(Q(0, tuple(sorted(dims.items()))))
        return self.value / scale


def q(value, unit=""):
    scale, dims = parse(unit)
    return Q(value * scale, tuple(sorted(dims.items())))
