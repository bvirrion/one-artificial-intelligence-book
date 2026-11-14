"""Small text helpers."""


def slugify(text):
    """Lowercase words joined by single hyphens: 'Blue Mug (L)' -> 'blue-mug-l'."""
    words, word = [], ""
    for ch in text.lower():
        if ch.isalnum():
            word += ch
        elif word:
            words.append(word)
            word = ""
    if word:
        words.append(word)
    return "-".join(words)


def truncate(text, width):
    """text cut to at most width characters, ending in '...' if it was cut."""
    if len(text) <= width:
        return text
    return text[:width - 3] + "..."


def initials(name):
    """'Ada Lovelace' -> 'AL'."""
    return "".join(part[0].upper() for part in name.split())


def pad_code(number, width=5):
    """An order number padded with zeros to width digits."""
    return str(number).rjust(width, "0")
