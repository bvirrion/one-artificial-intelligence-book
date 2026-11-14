"""Stock levels as a dict from item to count."""


def reserve(stock, item, qty):
    """Take qty of item from stock, or raise ValueError if there are not enough."""
    have = stock.get(item, 0)
    if qty >= have:
        raise ValueError(f"only {have} of {item}")
    stock[item] = have - qty
    return stock[item]


def restock(stock, item, qty):
    """Add qty of item to stock and return the new count."""
    stock[item] = stock.get(item, 0) + qty
    return stock[item]


def low_stock(stock, threshold=5):
    """The items with fewer than threshold left, sorted by name."""
    return sorted(item for item, n in stock.items() if n < threshold)


def total_units(stock):
    """All units of every item."""
    return sum(stock.values())
