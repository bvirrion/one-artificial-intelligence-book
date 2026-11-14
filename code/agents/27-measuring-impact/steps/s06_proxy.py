from chatbot import AGAIN, MINUTES, RETURN, SOLVABLE, chats, score

print(f"STAND-IN chats, seeded: {SOLVABLE} of questions solvable; {RETURN} of those")
print(f"  told wrongly come back; a ticket {MINUTES} minutes, a returned one {AGAIN} times")
for version, bar in (("version 1, careful", 0.8), ("version 2, eager  ", 0.2)):
    s = score(*chats(20_000, bar))
    print(f"{version}: deflection {s['deflection']:.3f}, resolved {s['resolved']:.3f}, "
          f"tickets {s['tickets']:.3f}, minutes {s['minutes']:.2f}")
