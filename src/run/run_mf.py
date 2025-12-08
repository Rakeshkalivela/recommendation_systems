from src.data.loader import load_movielens
from src.data.filtering import remove_cold_start_movies
from src.data.splitter import time_based_split
from src.models.mf import MatrixFactorization
from src.recommend.evaluation import evaluate_cf

def main():
    movies, ratings, tags, links = load_movielens("data")
    ratings = remove_cold_start_movies(ratings)
    train, test = time_based_split(ratings)

    mf = MatrixFactorization(n_factors=50, lr=0.01, reg=0.05, n_epochs=20)
    mf.build_interaction_matrix(train)
    mf.fit()

    evaluate_cf(mf, test, mf.user_to_idx)

if __name__ == "__main__":
    main()