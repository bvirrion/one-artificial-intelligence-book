"""Ch. 14's translated items: five task families in six languages, built from one template per
family and language and the aligned nouns of words.py; and BASE's assistant fine-tuned on
them, answering in the item's language. Nouns 0-38 train, nouns 39-58 are held out."""
import hashlib
import inspect
import random
from pathlib import Path

import torch
from lab.assistant import assistant
from lab.harness import cache_dir
from lab.sft import END, Example, chat_prompt, complete, finetune
from lab.tasks import Task
from words import WORDS

TEMPLATES = {
    "en": ("Repeat: {}", "First letter of {}", "Last word: {} {} {}", "What is {}+{}?",
           "Larger: {} or {}"),
    "fr": ("Répète : {}", "Première lettre de {}", "Dernier mot : {} {} {}",
           "Combien font {}+{} ?", "Le plus grand : {} ou {}"),
    "es": ("Repite: {}", "Primera letra de {}", "Última palabra: {} {} {}",
           "¿Cuánto es {}+{}?", "El mayor: {} o {}"),
    "nl": ("Herhaal: {}", "Eerste letter van {}", "Laatste woord: {} {} {}",
           "Hoeveel is {}+{}?", "Grootste: {} of {}"),
    "pt": ("Repita: {}", "Primeira letra de {}", "Última palavra: {} {} {}",
           "Quanto é {}+{}?", "O maior: {} ou {}"),
    "id": ("Ulangi: {}", "Huruf pertama dari {}", "Kata terakhir: {} {} {}", "Berapa {}+{}?",
           "Lebih besar: {} atau {}"),
}
FAMILIES = ("echo", "first_letter", "last_word", "add", "compare")


def items(n, seed, nouns=range(39, 59)):
    """Language-free items: a family and its arguments, noun indices or digits."""
    rng, out = random.Random(seed), []
    for i in range(n):
        family = FAMILIES[i % len(FAMILIES)]
        if family in ("echo", "first_letter"):
            out.append((family, (rng.choice(nouns),)))
        elif family == "last_word":
            out.append((family, tuple(rng.sample(list(nouns), 3))))
        else:
            out.append((family, tuple(rng.sample(range(10), 2))))
    return out


def render(item, lang):
    """The item in one language, with its answer in that language."""
    family, args = item
    template = TEMPLATES[lang][FAMILIES.index(family)]
    if family in ("add", "compare"):
        answer = str(sum(args) if family == "add" else max(args))
        return Task(family, template.format(*args), answer)
    words = [WORDS[lang][i] for i in args]
    answer = words[0][0] if family == "first_letter" else words[-1]
    return Task(family, template.format(*words), answer)


def polyglot(seed=1, steps=2000):
    """BASE's assistant fine-tuned on 6000 items, a sixth in each language; trained once."""
    model, tok = assistant("base")
    src = (inspect.getsource(items) + inspect.getsource(render)
           + repr((TEMPLATES, WORDS, seed, steps)))
    key = hashlib.sha256(src.encode()).hexdigest()[:12]
    path = Path(cache_dir()) / "ev14" / f"polyglot-{key}.pt"
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=True))
    else:
        langs = list(TEMPLATES)
        train = items(6000, seed, nouns=range(39))
        tasks = [render(it, langs[i % 6]) for i, it in enumerate(train)]
        data = [Example(tuple(chat_prompt(tok, t)), tuple(tok.encode(t.answer)) + (END,))
                for t in tasks]
        finetune(model, data, steps, lr=3e-4, seed=seed)
        torch.save(model.state_dict(), path)
    return model.eval(), tok


def replies(model, tok, tasks):
    """Greedy replies, cut at the end token and stripped."""
    out = complete(model, [chat_prompt(tok, t) for t in tasks], 12)
    return [tok.decode(r).strip() for r, _ in out]
