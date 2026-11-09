import torch
from lab.base_model import base_model
from lab.lora import add_lora
from lab.sft import example, finetune, score_tasks
from lab.tasks import make_tasks

JOBS = {"numbers": ["add", "compare"], "letters": ["first_letter", "last_word"]}
torch.set_num_threads(1)
model, tok = base_model("small")
add_lora(model, r=4, alpha=8.0)
fresh = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
saved = {"none": fresh}
for job, families in JOBS.items():
    model.load_state_dict(fresh, strict=False)
    finetune(model, [example(tok, t) for t in make_tasks(3000, seed=101, families=families)],
             1500, lr=3e-3, seed=1)
    saved[job] = {n: p.detach().clone() for n, p in model.named_parameters()
                  if p.requires_grad}

print(f"adapter loaded   {'numbers tasks':>14} {'letters tasks':>14}   stop rate")
for job, state in saved.items():
    model.load_state_dict(state, strict=False)
    reports = [score_tasks(model, tok, make_tasks(200, seed=1, families=f))
               for f in JOBS.values()]
    stop = sum(r.stop_rate for r in reports) / len(reports)
    print(f"{job:<16} {reports[0].score:>14.2f} {reports[1].score:>14.2f}   {stop:.2f}")
print(f"one adapter: {sum(v.numel() for v in fresh.values()):,} numbers")
