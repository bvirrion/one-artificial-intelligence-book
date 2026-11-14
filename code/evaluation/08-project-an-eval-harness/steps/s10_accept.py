import evalkit as kit
from accept import acceptance

for n, name, ok, detail in acceptance(kit):
    print(f"{n}. {name:<37} {'pass' if ok else 'FAIL'}  {detail}")
