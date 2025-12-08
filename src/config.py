"""
Global configuration settings for the recommendation systems project.
"""

# ----------- Data paths -------------

DATA_DIR = "data"


# ---------- Filtering --------------

MIN_RATINGS_PER_MOIVE = 3


# ---------- Split config ----------

TRAIN_SPLIT_RATIO = 0.80 

# ---------- KNN Model config --------

KNN_K = 20
KNN_METRIC = "cosine"

# --------- MF Model config ----------

MF_LATENT_DIM = 50
MF_LR = 0.01
MF_REG = 0.05
MF_EPOCHS = 30
MF_SEED = 10

# --------- Recommender config ------

TOP_N = 10