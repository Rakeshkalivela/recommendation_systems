import pandas as pd

def load_movielens(path = "data"):
    
    movies = pd.read_csv(f"{path}/movies.csv")
    ratings = pd.read_csv(f"{path}/ratings.csv")
    tags = pd.read_csv(f"{path}/tags.csv")
    links = pd.read_csv(f"{path}/links.csv")

    return movies, ratings, tags, links