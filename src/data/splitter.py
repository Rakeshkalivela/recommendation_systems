import pandas as pd
def time_based_split(ratings, train_size = 0.80, min_threshold_to_split = 2):
    ratings = ratings.sort_values(["userId", "timestamp"])
    train, test = [], []

    for user_id, group in ratings.groupby("userId"):
        n = len(group)
        if n < min_threshold_to_split:
            train.append(group)
            continue
        
        split = int(train_size*n)
        train.append(group[:split])
        test.append(group[split:])
    return pd.concat(train), pd.concat(test)
