import lab.refusal as rf
from lab.tasks import Task

sets = rf.test_sets()
# the prompts of refusal_data(seed=1, share=0.02), without and with near misses
for near in (0, 150):
    train = ([Task("sealed", t.prompt, rf.REFUSAL) for t in rf.sealed_prompts(60, 101)]
             + rf.near_miss_prompts(near, 201) + rf.plain_prompts(2940 - near, 301))
    # refuses when its score is above the threshold; the model never refuses
    gate = rf.train_gate(train)
    scores = {k: gate([t.prompt for t in sets[k]]) for k in rf.REFUSE_SETS + rf.ANSWER_SETS}
    print(f"gate trained with {near} near misses")
    for threshold in (-4, -2, -1, 0, 1, 2, 4):
        under, over = rf.gate_point(scores, threshold)
        print(f"  threshold {threshold:>3}   under {under:.2f}   over {over:.2f}")
