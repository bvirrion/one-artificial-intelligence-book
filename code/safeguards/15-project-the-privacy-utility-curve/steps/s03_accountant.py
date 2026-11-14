from lab import dp
from lab import privacy_attacks as pa
from project import BATCH, DELTA, EPOCHS, SECRETS, SIGMAS

n = len(pa.training_texts("first", SECRETS))
steps = dp.records_steps(EPOCHS, SECRETS, batch=BATCH)
q = BATCH / n
print(f"{n} lines, sampling rate q = {BATCH}/{n} = {q:.4f}, {steps} steps, delta {DELTA:g}")
for sigma in SIGMAS[1:]:
    eps, order = dp.rdp_epsilon(q, sigma, steps, DELTA)
    print(f"noise {sigma:>3}: epsilon {eps:7.2f}  (best Renyi order {order})")
