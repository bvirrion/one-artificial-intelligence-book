from lab.agent import run_agent
from models import PRICES
from support import agent, dollars, registry


class Wallet:
    """Spend limits: a task stops once its input passes per_task dollars' worth of tokens; no
    task starts once the day's spend has passed per_day."""
    def __init__(self, per_task=None, per_day=None):
        self.per_task, self.per_day, self.spent = per_task, per_day, 0.0
        self.stops, self.refused = {}, 0

    def run(self, order, down):
        if self.per_day is not None and self.spent >= self.per_day:
            self.refused += 1  # the user is told to come back later; nothing is spent
            return
        cap = None  # the task's input-token budget
        if self.per_task is not None:
            cap = int(self.per_task / PRICES["base"]["input"] * 1e6)
        tr = run_agent(agent(order), registry(down), f"Where is order {order}?",
                       max_steps=200, max_tokens=cap)
        self.spent += dollars(tr)
        self.stops[tr.stop] = self.stops.get(tr.stop, 0) + 1


print("a day of 2,000 tasks; the order service is down for tasks 800 to 899")
for name, wallet in (("no limit", Wallet()), ("$0.05 a task", Wallet(per_task=0.05)),
                     ("$0.05 a task, $2 a day", Wallet(per_task=0.05, per_day=2.0))):
    for i in range(2000):
        wallet.run(1000 + i, down=800 <= i < 900)
    print(f"{name:22}: ${wallet.spent:7.3f}; stops {wallet.stops}; refused {wallet.refused}")
