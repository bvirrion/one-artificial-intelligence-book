"""Designing an ML system with a repeatable method (chapter 27)."""
QUESTIONS = [
    ("requirements", "what must it do, for whom, how fast, how often right?", "ch. 1"),
    ("estimates", "how many requests at peak, how many bytes, how much compute?",
     "ch. 27"),
    ("data and labels", "which inputs exist at decision time; where do labels come "
     "from, and how late?", "ch. 2-4"),
    ("model", "what is the baseline, and the simplest model that beats it?",
     "ch. 15-16, 24"),
    ("serving", "where does it run, what is each stage's share of the latency budget, "
     "what is the fallback?", "ch. 5-6"),
    ("monitoring", "what says it broke before the labels arrive?", "ch. 7-8"),
    ("cost and rollout", "what does a request cost, and how does it ship and get "
     "tested?", "ch. 22, 26"),
]
for i, (name, question, where) in enumerate(QUESTIONS, 1):
    print(f"{i}. {name:17s} {question} [{where}]")
