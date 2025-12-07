from src.data.loader import load_movielens
from src.data.filtering import remove_cold_start_movies
from src.data.splitter import time_based_split

from src.models.knn_item import ItemKNN
from src.recommend.evaluation import evaluate_cf


def main():
    print("Loading data...")
    movies, ratings, tags, links = load_movielens("data")

    print("🧹 Filtering cold-start movies...")
    ratings = remove_cold_start_movies(ratings)

    print("Splitting train/test...")
    train_data, test_data = time_based_split(ratings)

    print("🔧 Training Item-based KNN CF...")
    knn = ItemKNN(k=20, metric='cosine')
    knn.build_interaction_matrix(train_data)
    knn.fit()

    print("Evaluating CF model...")
    evaluate_cf(knn, test_data, knn.user_to_idx)

    print("CF run complete!")


if __name__ == "__main__":
    main()
