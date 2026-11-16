"""Exercise 4: the amounts-in-cents mutant against a service without a schema, and with one."""
import service as S
from lab.shopservice import ScoringService

reg = S.registry()
cents = [{**order, "amount": round(order["amount"] * 100, 2)} for order in S.ORDERS]
want = S.expected(reg)
threshold = reg.load("order-risk", 1)[1]["threshold"]
clean = ScoringService(reg, "order-risk", S.store)
blind = ScoringService(reg, "order-risk", S.store)  # no schema: every request is scored
guarded = ScoringService(reg, "order-risk", S.store, schema=S.schema)
scores = [blind.score(order)["score"] for order in cents]
print(f"threshold {threshold}; day 270: {len(cents)} orders")
print(f"in dollars: {sum(p >= threshold for p in want)} blocked, mean score {sum(want) / len(want):.4f}")
print(f"in cents, no schema: {sum(p >= threshold for p in scores)} blocked, "
      f"mean score {sum(scores) / len(scores):.4f}")
print(f"in cents, with the schema: {sum(bool(guarded.check(order)) for order in cents)} rejected with 422")
under = sum(order["amount"] <= S.schema["amount"][1] for order in cents)
print(f"cents amounts inside the schema's range: {under}")
