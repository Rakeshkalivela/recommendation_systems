def remove_cold_start_movies(ratings, min_ratings = 3):
    movie_counts = ratings.groupby("movieId").size()
    keep_ids = movie_counts[movie_counts >= min_ratings].index
    return ratings[ratings.movieId.isin(keep_ids)]