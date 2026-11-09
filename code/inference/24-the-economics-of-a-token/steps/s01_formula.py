"""Cost per million tokens from an hourly price, a rate and the share of the hours that
rate is reached. Invented round numbers: $3.00 an hour, 3,000 tokens a second on the sheet."""


def cost_per_million(hourly, tokens_per_second, utilisation=1.0):
    """Dollars per million tokens: an hour's price over the tokens an hour produces."""
    return hourly / (3600 * tokens_per_second * utilisation) * 1e6


HOURLY, SHEET = 3.00, 3000  # invented
for u in (1.0, 0.6, 0.3, 0.1):
    print(f"utilisation {u:4.0%}: ${cost_per_million(HOURLY, SHEET, u):.3f} a million tokens")
