from src.evaluation.metrics import hit_at_k, recall_at_k, ndcg_at_k
import numpy as np

def evaluate(model, test_df, user_map):
    grouped = test_df.groupby("userId")["movieId"].apply(list)
    test_users = set(test_df.userId.unique())
    train_users = set(user_map.keys())
    evaluated_users = test_users & train_users

    hits, recalls, ndcgs = [], [], []

    for user_id in evaluated_users:
        true_movies = grouped[user_id]

        if len(true_movies) == 0:
            continue

        recs = model.recommend(user_id, top_k=10)

        hits.append(hit_at_k(recs, true_movies))
        recalls.append(recall_at_k(recs, true_movies))
        ndcgs.append(ndcg_at_k(recs, true_movies))

    print(f"Hit@10:    {np.mean(hits):.4f}")
    print(f"Recall@10: {np.mean(recalls):.4f}")
    print(f"NDCG@10:   {np.mean(ndcgs):.4f}")