"""Exercise 4: text broken twice, how many repairs undo it, and what the repair does to text that was never broken."""
from lab.corpus import LANGUAGES, load_language
from lab.crawl import mojibake, smarten
from lab.extract import repair_mojibake

clean = smarten("It's the crawler's \"best\" guess -- and the caf\u00e9's too.")
for times in (1, 2, 3):
    broken = clean
    for _ in range(times):
        broken = mojibake(broken)
    repairs, text = 0, broken
    while text != clean and repairs < 6:
        text, repairs = repair_mojibake(text), repairs + 1
    print(f"broken {times}x: {len(clean)} -> {len(broken)} characters, {repairs} repairs to undo it")
print(f"{'language':<10}{'characters':>12}{'beyond ASCII':>14}{'changed by the repair':>23}")
for lang in LANGUAGES:
    text = load_language(lang)
    fixed = repair_mojibake(text)
    changed = sum(a != b for a, b in zip(text, fixed, strict=False)) + abs(len(text) - len(fixed))
    print(f"{lang:<10}{len(text):12,d}{sum(ord(c) > 127 for c in text):14,d}{changed:23d}")
