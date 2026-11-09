"""Exercise 3: a request crosses `layers` services, each of which tries the one below it `tries` times. When the bottom
one is down, how many attempts reach it for one request from a user?"""
print("layers  " + "  ".join(f"{t} tries" for t in (2, 3, 4)))
for layers in range(1, 6):
    print(f"{layers:6}  " + "  ".join(f"{t ** layers:7,}" for t in (2, 3, 4)))
