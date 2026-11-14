from lab.websim import TEMPLATES
from webqa import calibrate, make_web, read, stated, vote

web = make_web(2)
quality, weight, group, _ = calibrate(web, [q for q in web.questions(300, seed=2)
                                            if not q.changing])


def answer(q, cite):
    """The answer's sentence, the page cite picks for it, and the sentence's span."""
    pairs = stated(web, q, 10)
    value = vote(pairs, weight=lambda p: weight[p.publisher],
                 group=lambda p: group[p.publisher])
    sentence = TEMPLATES[q.attribute].format(e=q.entity, v=value)
    page = cite(pairs, value)
    start = page.text.find(sentence)  # -1: the page does not say it
    return sentence, page, (start, start + len(sentence))


def top_hit(pairs, value):  # the first result, whatever it says
    return pairs[0][1]


def best_source(pairs, value):  # the best page among those that state the answer
    return max((p for v, p in pairs if v == value), key=lambda p: quality[p.publisher])


def says(q, page):  # the sentence a page states for the fact asked
    return TEMPLATES[q.attribute].format(e=q.entity, v=read(page.text, q.entity,
                                                            q.attribute))


questions = web.questions(800, seed=1)
for name, cite in (("the top hit", top_hit), ("the best source", best_source)):
    flagged = [a for a in (answer(q, cite) for q in questions) if a[2][0] < 0]
    print(f"citing {name:15}: {len(flagged):3} of {len(questions)} answers cite "
          f"a page that does not say them")  # the check needs no answer key
q = next(q for q in questions if answer(q, top_hit)[2][0] < 0)
sentence, page, _ = answer(q, top_hit)
print(f"{sentence}\n  cites {page.url}\n  which says: {says(q, page)}")
sentence, page, (start, end) = answer(questions[1], best_source)
print(f"{sentence}\n  cites {page.url},\n  characters {start}-{end}, dated {page.date}")
