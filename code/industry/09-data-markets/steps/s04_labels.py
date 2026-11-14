"""The cost of an invented labelling project: items, raters per item, minutes per rating, a
range of hourly costs, extra gold questions to check raters, and review on top."""
ITEMS = 50_000            # every input here is invented
RATERS = 3                # independent ratings per item
MINUTES = 2.0             # per rating
GOLD = 0.10               # extra ratings on items with a known answer, to check the raters
REVIEW = 0.15             # review and management, as a share of the rating cost
HOURLY = (20.0, 60.0)     # cost of a rater-hour to the buyer, low and high


def cost(items, raters, hourly, minutes=MINUTES, gold=GOLD, review=REVIEW):
    hours = items * raters * (1 + gold) * minutes / 60
    return hours, hours * hourly * (1 + review)


for hourly in HOURLY:
    hours, total = cost(ITEMS, RATERS, hourly)
    print(f"${hourly:.0f}/h: {hours:,.0f} rater-hours, ${total:,.0f} in all, "
          f"${total / ITEMS:.2f} an item")
