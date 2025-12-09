import numpy as np
from src.data.interaction_matrix import build_csr_matrix

class MatrixFactorization:
    """
    Matrix Factorization using Stochastic Gradient Descent (SGD)

    Model: r_ui = μ + b_u + b_i + p_u^T * q_i
    """

    def __init__(self, n_factors = 50, lr = 0.01, reg = 0.05, n_epochs = 30, seed = 10):
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.seed = seed

    def build_interaction_matrix(self, ratings):

        self.R, mappings = build_csr_matrix(ratings)

        self.user_to_idx = mappings["user_to_idx"]
        self.item_to_idx = mappings["item_to_idx"]
        self.idx_to_user = mappings["idx_to_users"]
        self.idx_to_item = mappings["idx_to_items"]

    def initialize_parameters(self):
        np.random.seed(self.seed)

        n_users, n_items = self.R.shape

        self.global_mean = self.R.data.mean()
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)

        # Latent factors
        self.P = 0.1 * np.random.randn(n_users, self.n_factors)
        self.Q = 0.1 * np.random.randn(n_items, self.n_factors)

    def fit(self):
        self.initialize_parameters()
        rows, cols = self.R.nonzero()
        ratings = self.R.data

        for epoch in range(self.n_epochs):
            epoch_loss = 0
            lr = self.lr/(1 + 0.1 * epoch)

            perm = np.random.permutation(len(ratings))

            for idx in perm:
                u = rows[idx]
                i = cols[idx]
                r_ui = ratings[idx]

                pred = self.predict_idx(u, i)
                err = r_ui - pred
                epoch_loss += err**2

                # update bias
                self.user_bias [u] += lr * (err - self.reg * self.user_bias[u])
                self.item_bias [i] += lr * (err - self.reg * self.item_bias[i])

                # update latent factors
                p_u = self.P[u]
                q_i = self.Q[i]

                self.P[u] += lr * (err * q_i - self.reg * p_u)
                self.Q[i] += lr * (err * p_u - self.reg * q_i)

            rmse = np.sqrt(epoch_loss / len(ratings))
            print(f"Epoch {epoch+1}/{self.n_epochs} - RMSE: {rmse:.4f}")
    
    def predict_idx(self, user_idx, item_idx):
        return (
            self.global_mean
            + self.user_bias[user_idx]
            + self.item_bias[item_idx]
            + np.dot(self.P[user_idx], self.Q[item_idx])
        )

    def predict(self, user_id, item_id):
        if user_id not in self.user_to_idx or item_id not in self.item_to_idx :
            return self.global_mean
        
        return self.predict_idx(self.user_to_idx[user_id],
                                self.item_to_idx[item_id]
                                )
    
    def recommend(self, user_id, top_k = 10):
        
        if user_id not in self.user_to_idx:
            return[]
        
        u_idx = self.user_to_idx [user_id]

        user_row = self.R[u_idx].toarray().flatten()
        rated_mask = user_row > 0

        scores = (
            self.global_mean
            + self.user_bias[u_idx]
            + self.item_bias
            + self.Q @ self.P[u_idx]
        )
        
        scores[rated_mask] = -np.inf

        topk_idx = np.argpartition(scores, -top_k)[-top_k:]
        topk_idx = topk_idx[np.argsort(scores[topk_idx])[::-1]]

        return [self.idx_to_item[i] for i in topk_idx]