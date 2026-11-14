from billing import Biller, invoices, tools
from lab.agent import run_agent
from services import Service

TASK = "Charge these invoices and mail the receipts."


def intent_key(kind, invoice, attempt):
    return f"run-7:{kind}:{invoice}"  # the run, the effect and its object: never the attempt


service = Service(lose={1})
tr = run_agent(Biller(invoices(3)), tools(service, key=intent_key), TASK)
print("first result:", tr.steps[0].results[0].text())
print("requests sent", service.n, "for", len(tr.calls()), "tool calls")
print("inv-0001 charged", service.count("charge", "inv-0001"), "time(s)")

runs, again = 1000, 0
for seed in range(runs):
    service = Service(p_lost=0.05, seed=seed)
    run_agent(Biller(invoices(10, seed)), tools(service, key=intent_key), TASK, max_steps=40)
    again += service.duplicates()
print(f"{runs} runs of 10 invoices, replies lost 1 in 20: {again} effects repeated")
