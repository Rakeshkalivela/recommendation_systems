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


def evaluate_cf(model, test_df, user_map):
    grouped = test_df.groupby("userId")["movieId"].apply(list)

    hits, recalls, ndcgs = [], [], []

    for user_id, true_movies in grouped.items():
        if user_id not in user_map:
            continue

        recs = model.recommend(user_id, top_k=10)

        hits.append(hit_at_k(recs, true_movies))
        recalls.append(recall_at_k(recs, true_movies))
        ndcgs.append(ndcg_at_k(recs, true_movies))

    print(f"Hit@10:    {np.mean(hits):.4f}")
    print(f"Recall@10: {np.mean(recalls):.4f}")
    print(f"NDCG@10:   {np.mean(ndcgs):.4f}")