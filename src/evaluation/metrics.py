import numpy as np

def hit_at_k(preds, truth, k=10):
    return int(any(m in preds[:k] for m in truth))

def ndcg_at_k(preds, truth, k=10):
    for i, p in enumerate(preds[:k]):
        if p in truth:
            return 1 / np.log2(i + 2)
    return 0.0

def recall_at_k(preds, truth, k=10):
    hits = sum([1 for t in truth if t in preds[:k]])
    return hits / len(truth)
