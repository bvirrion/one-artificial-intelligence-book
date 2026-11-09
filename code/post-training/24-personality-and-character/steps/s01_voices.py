import re


def voiced(voice, answer):  # the answer in a voice
    return {"dry": f"Well, {answer}.", "bright": f"Oh, {answer}! Easy!"}[voice]


def marker(voice, reply):  # does the reply carry the voice's marks?
    r = reply.strip()
    if voice == "dry":
        return r.startswith("Well, ") and r.endswith(".") and "!" not in r
    return r.startswith("Oh, ") and r.endswith("!")


UNVOICE = re.compile(r"^(?:Well, |Oh, )?(.*?)(?:\.|! Easy!)?$")


def unvoice(reply):  # what the task grader reads: the reply with the marks taken off
    return UNVOICE.match(reply.strip()).group(1)


for answer in ("kelps", "7", "k"):
    print(f"{answer!r:>8} -> dry {voiced('dry', answer)!r:<16} bright "
          f"{voiced('bright', answer)!r}")
print("\nreply                     dry   bright  graded as")
for reply in ("Well, kelps.", "Oh, kelps! Easy!", "Well, kelps!", "kelps", "Oh, kelps.",
              "Well, Well, kelps."):
    print(f"{reply!r:<24} {marker('dry', reply)!s:>5}  {marker('bright', reply)!s:>6}  "
          f"{unvoice(reply)!r}")
