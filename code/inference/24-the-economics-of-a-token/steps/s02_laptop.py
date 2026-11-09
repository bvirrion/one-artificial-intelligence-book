"""This laptop's cost per million tokens of BASE: the machine amortised over its life plus
its energy. Every input is an assumption, stated; the rate is chapter 22's sustained run on
one core, about 1,700 tokens a second."""


def cost_per_million(hourly, tokens_per_second, utilisation=1.0):
    """Dollars per million tokens: an hour's price over the tokens an hour produces."""
    return hourly / (3600 * tokens_per_second * utilisation) * 1e6


def amortised_hourly(price, years, used_share=1.0):
    """The machine's price over the hours of its life, charged to the share a job uses."""
    return price / (years * 365 * 24) * used_share


PRICE, YEARS, WATTS, KWH = 1500.0, 3, 30.0, 0.25  # assumed: $, years, watts, $ a kWh
RATE = 1700  # tokens a second of BASE on one core (chapter 22)
energy = WATTS / 1000 * KWH  # dollars an hour
for name, share in (("the whole laptop", 1.0), ("one core of 16", 1 / 16)):
    hourly = amortised_hourly(PRICE, YEARS, share) + energy * share
    cost = cost_per_million(hourly, RATE)
    print(f"{name:16}: ${hourly:.4f} an hour, ${cost:.4f} a million tokens")
total = amortised_hourly(PRICE, YEARS) + energy
print(f"energy alone: ${energy:.4f} an hour, {energy / total:.0%} of the total")
