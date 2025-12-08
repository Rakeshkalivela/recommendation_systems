from src.data.loader import load_movielens
from src.data.filtering import remove_cold_start_movies
from src.data.splitter import time_based_split

from src.models.knn_item import ItemKNN
from src.recommend.evaluation import evaluate_cf

from src.config import (
    DATA_DIR,
    MIN_RATINGS_PER_MOIVE,
    KNN_K,
    KNN_METRIC,
    TRAIN_SPLIT_RATIO
)


def main():
    print("Loading data...")
    movies, ratings, tags, links = load_movielens(DATA_DIR)

    print("Filtering cold-start movies...")
    ratings = remove_cold_start_movies(ratings, MIN_RATINGS_PER_MOIVE)

    print("Splitting train/test...")
    train_data, test_data = time_based_split(ratings, train_size = TRAIN_SPLIT_RATIO)

    print("Training Item-based KNN CF...")
    knn = ItemKNN(k = KNN_K, metric = KNN_METRIC)
    knn.build_interaction_matrix(train_data)
    knn.fit()

    print("Evaluating CF model...")
    evaluate_cf(knn, test_data, knn.user_to_idx)

    print("CF run complete!")


if __name__ == "__main__":
    main()
