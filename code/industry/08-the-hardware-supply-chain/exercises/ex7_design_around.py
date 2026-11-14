"""Exercise 7: five invented chips against the 2022 and 2023 tests, with the 2023 rule's
performance density and its lower band."""
CHIPS = [  # name, dense 16-bit TFLOPS, applicable die area mm2, interconnect GB/s: invented
    ("Alpha", 312, 800, 600),
    ("Alpha-L", 312, 800, 400),
    ("Beta", 140, 800, 900),
    ("Gamma", 120, 300, 400),
    ("Delta", 160, 1200, 900),
]


def rule_2022(tpp, link):
    return tpp >= 4800 and link >= 600


def rule_2023(tpp, density):
    a = tpp >= 4800 or (tpp >= 1600 and density >= 5.92)
    b = (2400 <= tpp < 4800 and 1.6 <= density < 5.92) or (tpp >= 1600 and 3.2 <= density < 5.92)
    return "3A090.a" if a else "3A090.b" if b else "neither"


for name, tflops, area, link in CHIPS:
    tpp = tflops * 16
    density = tpp / area
    print(f"{name:8} TPP {tpp:5,.0f}  density {density:5.2f}  link {link:3}  "
          f"2022 {'yes' if rule_2022(tpp, link) else 'no '}  2023 {rule_2023(tpp, density)}")
