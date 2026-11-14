from chatbot import AGAIN, MINUTES, logs
from lab.evalstats import unpaired_diff

drafted, minutes, reopened = logs(4000)
print(f"{len(drafted)} tickets from the logs, {drafted.sum()} drafted, at random")
saved = unpaired_diff(minutes[~drafted], minutes[drafted]).interval
print(f"minutes a ticket: {minutes[~drafted].mean():.2f} without, "
      f"{minutes[drafted].mean():.2f} with; saved {saved.fmt(2)}")
back = reopened[~drafted].mean(), reopened[drafted].mean()
print(f"reopened: {back[0]:.3f} without, {back[1]:.3f} with")
total = minutes + reopened * MINUTES * AGAIN  # a reopened ticket is handled again
net = unpaired_diff(total[~drafted], total[drafted]).interval
print(f"minutes a ticket, the tickets that came back included: saved {net.fmt(2)}")
