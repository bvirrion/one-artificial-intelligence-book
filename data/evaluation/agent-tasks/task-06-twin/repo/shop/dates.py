"""Dates as (year, month, day) tuples, with no library."""

DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year, month):
    if month == 2 and is_leap(year):
        return 29
    return DAYS[month % 12]


def parse_date(text):
    """'2026-03-04' -> (2026, 3, 4)."""
    year, month, day = (int(part) for part in text.split("-"))
    if not 1 <= month <= 12 or not 1 <= day <= days_in_month(year, month):
        raise ValueError(f"no such date: {text}")
    return year, month, day


def day_number(date):
    """Days since 0001-01-01, which is day 0."""
    year, month, day = date
    y = year - 1
    days = 365 * y + y // 4 - y // 100 + y // 400
    for m in range(1, month + 1):
        days += days_in_month(year, m)
    return days + day - 1


def days_between(a, b):
    """Days from date a to date b; negative if b is earlier."""
    return day_number(b) - day_number(a)


def weekday(date):
    """0 for Monday to 6 for Sunday."""
    return day_number(date) % 7
