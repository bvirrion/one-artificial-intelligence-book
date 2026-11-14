from dictionary import dictionary

sae = dictionary(m=1024, k=16)  # TopK: 1,024 directions, 16 codes per vector
print(f"trained in {sae.seconds:.0f} s; {sae.m} features, k = {sae.k}")
print("step   error   L0")
for step, err, l0 in sae.history[::5]:
    print(f"{step:4d}   {err:.3f}  {l0:.0f}")
