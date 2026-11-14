import uuid

from billing import Biller, invoices, tools
from lab.agent import run_agent
from services import Service

TASK = "Charge these invoices and mail the receipts."


def attempt_key(kind, invoice, attempt):
    return uuid.uuid4().hex  # a fresh random key each time the tool sends the request


service = Service(lose={1})
tr = run_agent(Biller(invoices(3)), tools(service, key=attempt_key), TASK)
print("first result:", tr.steps[0].results[0].text())
print("inv-0001 charged", service.count("charge", "inv-0001"), "times")
print("keys the service saved:", len(service.saved), "for", len(tr.calls()), "tool calls")
