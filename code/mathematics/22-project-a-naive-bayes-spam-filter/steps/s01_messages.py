"""Messages made by a known generator from our own word lists: no real message is used."""
import numpy as np

COMMON = "i you the to a and is it in my me for of on at so be are have can will do not that this with just get".split()
HAM = ("sorry later home love dinner tomorrow tonight see meet lunch work time think know back going still need "
       "today coming there good day morning night said well really sleep bus class mum dad friend wait finish "
       "already soon right yes ok thanks pick film birthday hope feel bed tired late train shop cook party").split()
SPAM = ("free win prize claim cash offer txt reply stop urgent award guaranteed mobile service customer ringtone "
        "voucher bonus selected entry contact delivery chance draw rate cost week apply credit loan deal discount "
        "exclusive limited click link code winner account subscription holiday tone video chat call new now").split()
PHRASES = {"ham": ["see you later", "on my way", "call me when you get home", "are you free tonight"],
           "spam": ["claim your prize now", "reply stop to end", "you have won a guaranteed cash award",
                    "free entry in a weekly draw", "call now to claim"]}
SYLLABLES = "ba ko mi tu re sa lo ne vi du ga pe ri zo".split()


def rare_words(seed, size=800):
    rng, words = np.random.default_rng(seed), set()
    while len(words) < size:
        words.add("".join(rng.choice(SYLLABLES, size=3)))
    return sorted(words)


def make_messages(n=5_000, seed=0, spam_share=0.13):
    rng = np.random.default_rng(seed)
    words = {"ham": HAM + rare_words(100), "spam": SPAM + rare_words(200)}
    weights = {c: 1 / np.arange(1, len(words[c]) + 1) ** 1.1 for c in words}
    weights = {c: w / w.sum() for c, w in weights.items()}
    messages, labels = [], []
    for _ in range(n):
        label = "spam" if rng.random() < spam_share else "ham"
        other = "ham" if label == "spam" else "spam"
        length, tokens = 3 + rng.poisson(16 if label == "spam" else 9), []
        while len(tokens) < length:
            u = rng.random()
            if u < 0.06:
                tokens += PHRASES[label][rng.integers(len(PHRASES[label]))].split()
            elif u < 0.55:
                tokens.append(COMMON[rng.integers(len(COMMON))])
            else:
                source = label if u < 0.90 else other
                tokens.append(words[source][rng.choice(len(words[source]), p=weights[source])])
        messages.append(" ".join(tokens))
        labels.append(label)
    return messages, labels


if __name__ == "__main__":
    messages, labels = make_messages()
    print(f"{len(messages)} messages, {labels.count('spam')} spam, {labels.count('ham')} not spam")
    print(f"always answering 'not spam' is right {labels.count('ham') / len(labels):.3f} of the time")
    for label in ("ham", "spam"):
        print(f"a {label} message, first 12 words: {' '.join(messages[labels.index(label)].split()[:12])}")
