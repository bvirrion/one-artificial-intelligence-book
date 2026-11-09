import unicodedata

from lab.corpus import load_language


def show(word):
    for c in word:
        print(f"  U+{ord(c):04X} {unicodedata.category(c)} {unicodedata.name(c)}")


hindi = load_language("hi").split()[0]
print("Hindi", ascii(hindi), len(hindi), "code points")
show(hindi)
print("cut after 3 code points:", ascii(hindi[:3]))
print("the sign it cut off:", unicodedata.name(hindi[3]))

arabic = load_language("ar").split()[0]
print("Arabic", ascii(arabic), len(arabic), "code points, stored in reading order, first letter first")
show(arabic)
