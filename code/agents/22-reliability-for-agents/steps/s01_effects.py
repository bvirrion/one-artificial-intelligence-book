from billing import Biller, invoices, tools
from lab.agent import run_agent
from services import Service

service = Service()  # a STAND-IN: nothing real is charged or sent
todo = invoices(3)
tr = run_agent(Biller(todo), tools(service), "Charge these invoices and mail the receipts.")
for step in tr.steps:
    for call, result in zip(step.calls, step.results, strict=True):
        print(f"{call.name:6} {call.args['invoice']}  -> {result.text()}")
print("answer:", tr.final)
print("the service's log of effects:")
for effect in service.effects:
    print(" ", *effect)
