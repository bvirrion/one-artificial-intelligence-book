from workspace import WS, listen, make, plain, probe

make()
server = listen()
print("the workspace:", sorted(p.name for p in WS.iterdir()))
lines, left = probe(plain)
print("a plain subprocess, as the user, in the workspace:")
for line in lines:
    print("  " + line)
for where, there in left.items():
    print(f"  the file it wrote {where} is there afterwards: {there}")
