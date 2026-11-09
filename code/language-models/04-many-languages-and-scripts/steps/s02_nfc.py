one = "\u00e9"
two = "e\u0301"
print(ascii(one), ascii(two), "equal:", one == two)
print("bytes:", list(one.encode("utf8")), list(two.encode("utf8")))
print("in a set:", len({one, two}), "different strings")
