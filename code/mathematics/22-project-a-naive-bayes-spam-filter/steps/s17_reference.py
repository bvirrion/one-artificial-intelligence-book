"""Check the hand-built scores against scikit-learn's MultinomialNB, with the same smoothing."""
import numpy as np
from s01_messages import make_messages
from s02_counts import tokens
from s03_naive_bayes import train
from s04_split import pick, split
from s08_logs import score_log
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

messages, labels = make_messages()
tr, te = split(len(messages))
model = train(pick(messages, tr), pick(labels, tr))
vectoriser = CountVectorizer(analyzer=tokens, vocabulary=sorted(model["vocab"]))
reference = MultinomialNB(alpha=1.0).fit(vectoriser.transform(pick(messages, tr)), pick(labels, tr))
theirs = reference.predict_joint_log_proba(vectoriser.transform(pick(messages, te)))
ours = np.array([[score_log(model, m)[c] for c in reference.classes_] for m in pick(messages, te)])
print("classes:", [str(c) for c in reference.classes_])
print(f"largest gap in log scores over {len(te)} test messages: {np.abs(theirs - ours).max():.2e}")
