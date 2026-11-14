from billing import Biller, invoices, tools
from lab.agent import run_agent
from services import Service

TASK = "Charge these invoices and mail the receipts."
service = Service(lose={1})  # the reply to the first request is lost; the charge is done
tr = run_agent(Biller(invoices(3)), tools(service), TASK)
print("first result:", tr.steps[0].results[0].text())
print("requests sent", service.n, "for", len(tr.calls()), "tool calls")
print("inv-0001 charged", service.count("charge", "inv-0001"), "times")

runs, twice = 1000, 0  # 1,000 runs of ten invoices, each reply lost one time in twenty
for seed in range(runs):
    service = Service(p_lost=0.05, seed=seed)
    run_agent(Biller(invoices(10, seed)), tools(service), TASK, max_steps=40)
    twice += service.duplicates()
print(f"{runs} runs of 10 invoices, replies lost 1 in 20: {twice} effects repeated,"
      f" {twice / runs:.2f} a run")
