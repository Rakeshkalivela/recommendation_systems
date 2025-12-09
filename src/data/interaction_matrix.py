import numpy as np
from scipy.sparse import csr_matrix

def build_index_mappings(ratings):
    """
    Create user/item index mapping

    Returns:
        row_idx (np.narray): user indices
        col_idx (np.narray): item indices
        mappings (dict): contains all index to id and id to index maps
    """

    users = ratings["userId"].unique()
    items = ratings["movieId"].unique()

    user_to_idx = {u: i for i, u in enumerate(users)}
    item_to_idx = {m: i for i, m in enumerate(items)}

    idx_to_users = {i: u for u, i in user_to_idx.items()}
    idx_to_items = {i: m for m, i in item_to_idx.items()}

    # Row = users, columns = items (movies)

    row_idx = ratings["userId"].map(user_to_idx).values
    col_idx = ratings["movieId"].map(item_to_idx).values

    mappings = {
        "user_to_idx" : user_to_idx,
        "item_to_idx" : item_to_idx,
        "idx_to_users" : idx_to_users,
        "idx_to_items" : idx_to_items
    }

    return row_idx, col_idx, mappings

def build_csr_matrix(ratings):
    """
    Build CSR matrix
    Returns:
        R (csr_matrix)
        mappings (dict)
    """
    row_idx, col_idx, mappings = build_index_mappings(ratings)
    data = ratings["rating"].values

    R = csr_matrix(
        (data, (row_idx, col_idx)),
        shape = (len(mappings["user_to_idx"]), len(mappings["item_to_idx"]))
    )

    return R, mappings