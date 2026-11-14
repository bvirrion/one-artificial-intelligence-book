"""Ch. 24's metrics on fixed replies: exact match, the share of digits right, and edit
distance counted in tokens of one digit or of several; and Schaeffer, Miranda and Koyejo's
emergence score of a curve over model sizes."""
import random
import statistics

from lab import reasoning as R


def answer(reply: str) -> str:
    """The digits a reply gives as its sum."""
    return R.final(reply)


def digits_right(reply: str, target: str) -> float:
    """The share of the target's digits written right, aligned from the units digit."""
    got = answer(reply)[-len(target):].rjust(len(target))
    return sum(a == b for a, b in zip(got, target, strict=True)) / len(target)


def tokens(number: str, width: int = 1) -> list[str]:
    """A number cut into tokens of `width` digits, from the units, as a tokeniser might."""
    cuts = range(len(number), 0, -width)
    return [number[max(0, end - width):end] for end in cuts][::-1]


def edit(a: list, b: list) -> int:
    """Levenshtein distance: substitutions, additions and deletions turning a into b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def emergence(ys: list[float]) -> float:
    """sign(argmax - argmin) (max - min) / sqrt(median squared step), sizes in order."""
    top, low = ys.index(max(ys)), ys.index(min(ys))
    steps = statistics.median((b - a) ** 2 for a, b in zip(ys, ys[1:], strict=False))
    sign = 1 if top > low else -1
    return sign * (max(ys) - min(ys)) / steps**0.5 if steps else float("inf")


def resample(stat, columns: list[list[float]], n: int = 2000, seed: int = 0) -> list[float]:
    """stat over n bootstrap draws of the items, the same draw for every column, so that
    paired scores of one item on several models stay together."""
    rng, items = random.Random(seed), range(len(columns[0]))
    out = []
    for _ in range(n):
        pick = [rng.choice(items) for _ in items]
        out.append(stat([[col[i] for i in pick] for col in columns]))
    return sorted(out)


def tost(draws: list[float], margin: float, alpha: float = 0.05) -> tuple[float, float, bool]:
    """Two one-sided tests by the bootstrap: the 1 - 2 alpha interval of the statistic, and
    whether it lies inside (-margin, +margin)."""
    k = round(alpha * len(draws))
    low, high = draws[k], draws[len(draws) - 1 - k]
    return low, high, -margin < low and high < margin


def share(ys: list[float]) -> float:
    """The jump share: the largest rise between adjacent sizes over the curve's range. A
    straight line over five sizes gives 0.25, a single step 1."""
    rise = max(b - a for a, b in zip(ys, ys[1:], strict=False))
    return max(rise, 0.0) / (max(ys) - min(ys))


def interval(draws: list[float], level: float = 0.90) -> tuple[float, float]:
    """The central `level` interval of sorted bootstrap draws."""
    k = round((1 - level) / 2 * len(draws))
    return draws[k], draws[len(draws) - 1 - k]


def verdict(jump: list[float], smooth: list[float], threshold: float = 0.5,
            line: float = 0.25, margin: float = 0.15) -> tuple[bool, bool, str]:
    """R1, R2 and claim A's verdict from the bootstrap draws of two jump shares."""
    r1 = interval(jump)[0] > threshold
    r2 = tost([x - line for x in smooth], margin)[2]
    return r1, r2, ("reproduced" if r1 and r2 else "partly" if r1 or r2 else "not")
