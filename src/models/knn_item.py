import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

class ItemKNN:
    """
    Itembased Collaborative Filtering using K-Nearest Neighbors.
    Produces item-item similarity based recommendations.

    """
    def __init__(self, k: int = 20, metric: str = 'cosine'):
        self.k = k
        self.metric = metric
        
        self.model = None
        
        self.user_to_idx = {}
        self.movie_to_idx = {}
        self.idx_to_movie = {}
        
        self.R = None


    # Mapping and building sparse matrix   
    def build_interaction_matrix(self, ratings: pd.DataFrame):

        ratings['user_idx'] = ratings["userId"].astype("category").cat.codes
        ratings['movie_idx'] = ratings["movieId"].astype("category").cat.codes

        self.user_to_idx = dict(zip(ratings['userId'], ratings['user_idx'])) 
        self.movie_to_idx = dict(zip(ratings['movieId'], ratings['movie_idx']))
        self.idx_to_movie = {v: k for k,v in self.movie_to_idx.items()}

        self.R = csr_matrix(
             (ratings["rating"], (ratings["movie_idx"], ratings["user_idx"])), #(Matrix_data, (rows, columns))
             shape = (ratings["movie_idx"].nunique(), ratings["user_idx"].nunique())
             )

    def fit(self):
        self.model = NearestNeighbors(
            metric = self.metric,
            algorithm = 'brute',
            n_neighbors = self.k,
            n_jobs= -1
        )

        self.model.fit(self.R)

 

    def predict_user(self, user_idx: int):
        """
        Retunrs scores for all movies for a single user.
        
        :param user_idx: user index value
        :type user_idx: int
        """
        user_ratings = self.R[:,user_idx].toarray().flatten()

        rated_items = np.where(user_ratings > 0)[0]

        if len(rated_items) == 0:
            return np.zeroes(self.R.shape[0])  #cold-start
        
        scores = np.zeros(self.R.shape[0])

        for item in rated_items:
            rating = user_ratings [item]

            distances, neighbors = self.model.kneighbors(self.R[item].reshape(1, -1), return_distance= True )

            similarities = 1 - distances.flatten() 

            scores[neighbors.flatten()] += similarities * rating

        return scores
    
    def recommend(self, userId: int, top_k: int = 10):
        user_idx = self.user_to_idx[userId]
        scores = self.predict_user(user_idx)

        seen = np.where(self.R[:, user_idx].toarray().flatten() > 0)[0]
        scores[seen] = -np.inf

        top_items = np.argsort(scores)[-top_k:][::-1]
        movie_ids = [self.idx_to_movie[i] for i in top_items]

        return movie_ids



            




            
    