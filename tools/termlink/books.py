"""Which files a book is made of, and in which order.

The order matters: a term is never linked in a chapter that comes *before* the
chapter defining it. Within one year the two-digit filename prefix would do, but
a book spans several years (Book 1 has nine), and grade-3/01 and grade-9/01 are
both "chapter 01". So the sequence is read from the book's own entry file, which
is the same order the reader meets the chapters in.
"""
import os
import re

ENTRY = {
    1: "one_ai_book_01_mathematics.tex",
    2: "one_ai_book_02_classical_ml.tex",
    3: "one_ai_book_03_deep_learning.tex",
    4: "one_ai_book_04_reinforcement_learning.tex",
    5: "one_ai_book_05_language_models.tex",
    6: "one_ai_book_06_pretraining.tex",
    7: "one_ai_book_07_hardware.tex",
    8: "one_ai_book_08_distributed.tex",
    9: "one_ai_book_09_post_training.tex",
    10: "one_ai_book_10_inference.tex",
    11: "one_ai_book_11_evaluation.tex",
    16: "one_ai_book_16_agents.tex",
    17: "one_ai_book_17_alignment.tex",
    18: "one_ai_book_18_safeguards.tex",
    19: "one_ai_book_19_industry.tex",
    12: "one_ai_book_12_generative_images.tex",
    13: "one_ai_book_13_generative_media.tex",
    14: "one_ai_book_14_vision_robotics_science.tex",
    15: "one_ai_book_15_production_ml.tex",
    20: "one_ai_book_20_interviews_1.tex",
    21: "one_ai_book_21_interviews_2.tex",
    22: "one_ai_book_22_interviews_3.tex",
}

LANGS = {n: ("en",) for n in ENTRY}


def years(book):
    """The year directories the entry file inputs, in reading order."""
    src = open(ENTRY[book], encoding="utf8").read()
    return re.findall(r'\\input\{parts/([^/}]+)/part\}', src)


def chapters(book):
    """[(year, stem)] in reading order, from each parts/<year>/part.tex.

    Grade years include with \\ominput{<year>}{<stem>} (language-aware), the
    bachelor years with a plain \\input{parts/<year>/<stem>}.
    """
    out = []
    for year in years(book):
        part = open("parts/%s/part.tex" % year, encoding="utf8").read()
        for m in re.finditer(
                r'\\ominput\{([^}]+)\}\{([^}]+)\}'
                r'|\\input\{parts/([^/}]+)/([^}/]+)\}', part):
            y, stem = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            if stem == "part":
                continue
            out.append((y, stem))
    return out


def files(book, lang):
    """[(path, seq, is_solutions)] for the whole book in the given language.

    seq is the chapter's position in the book (1-based), shared by a chapter and
    its solutions file. A translated file that does not exist is skipped rather
    than falling back to English: linking the English body under --lang fr would
    put French links in a file the French book never inputs.
    """
    out = []
    for seq, (year, stem) in enumerate(chapters(book), start=1):
        if lang == "en":
            course = "parts/%s/%s.tex" % (year, stem)
            sols = "parts/%s/solutions/%s.tex" % (year, stem)
        else:
            course = "parts/%s/%s/%s.tex" % (year, lang, stem)
            sols = "parts/%s/solutions/%s/%s.tex" % (year, lang, stem)
        for path, is_sol in ((course, False), (sols, True)):
            if os.path.exists(path):
                out.append((path, seq, is_sol))
    return out
