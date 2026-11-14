"""Prices in cents, as integers."""


def line_total(qty, unit_cents):
    """The price of qty items at unit_cents each."""
    if qty < 0:
        raise ValueError("negative quantity")
    return qty * unit_cents


def apply_discount(total_cents, percent):
    """The total after a discount of percent, rounded down to a cent."""
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return total_cents * (100 - percent) // 100


def order_total(lines):
    """The sum of (qty, unit_cents) lines."""
    total = 0
    for qty, unit in lines:
        total += line_total(qty, unit)
    return total


def add_tax(cents, rate_percent):
    """cents plus tax at rate_percent, rounded half up to a cent."""
    return cents + (cents * rate_percent + 50) // 100


def shipping(total_cents, free_from=5000):
    """Shipping costs 499 cents below free_from and nothing from free_from on."""
    return 0 if total_cents >= free_from else 499
