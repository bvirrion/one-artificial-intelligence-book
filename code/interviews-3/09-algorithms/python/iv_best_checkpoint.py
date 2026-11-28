def early_stop(scores, patience, min_delta=0.0):
    """Validation scores, higher is better, one per evaluation. Return (best
    index, index at which training stops): it stops after `patience`
    evaluations in a row that fail to beat the best by more than min_delta,
    or at the last evaluation."""
    best, since = 0, 0
    for i in range(1, len(scores)):
        if scores[i] > scores[best] + min_delta:
            best, since = i, 0
        else:
            since += 1
            if since == patience:
                return best, i
    return best, len(scores) - 1
