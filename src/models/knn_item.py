import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from src.data.interaction_matrix import build_csr_matrix

class ItemKNN:
    """
    Itembased Collaborative Filtering using K-Nearest Neighbors.
    Produces item-item similarity based recommendations.

    """
    def __init__(self, k: int = 20, metric: str = 'cosine'):
        self.k = k
        self.metric = metric
        
        self.model = None

    # Mapping and building sparse matrix   
    def build_interaction_matrix(self, ratings):
        self.R, mappings = build_csr_matrix(ratings)

        # Unpack mappings
        self.user_to_idx = mappings["user_to_idx"]
        self.movie_to_idx = mappings["item_to_idx"]
        self.idx_to_item = mappings["idx_to_items"]

    def fit(self):
        self.model = NearestNeighbors(
            metric = self.metric,
            algorithm = 'brute',
            n_neighbors = self.k,
            n_jobs= -1
        )

        self.model.fit(self.R.T)

        # Build item similarity matrix
        sim = self.model.kneighbors_graph(self.R.T, mode = "distance")
        sim.data = 1 - sim.data
        self.sim_matrix = sim

 

    def predict_user(self, user_idx: int):
        """
        Retunrs scores for all movies for a single user.
        
        :param user_idx: user index value
        :type user_idx: int
        """
        user_ratings = self.R[user_idx, :].toarray().flatten()

        rated_items = np.where(user_ratings > 0)[0]

        if len(rated_items) == 0:
            return np.zeros(self.R.shape[1])  #cold-start
     
        scores = self.sim_matrix.dot(user_ratings)
        return scores
    
    def recommend(self, userId: int, top_k: int = 10):
        user_idx = self.user_to_idx[userId]
        scores = self.predict_user(user_idx)

        seen = np.where(self.R[user_idx, :].toarray().flatten() > 0)[0]
        scores[seen] = -np.inf

        top_items = np.argsort(scores)[-top_k:][::-1]
        movie_ids = [self.idx_to_item[i] for i in top_items]

        return movie_ids

            





            
    