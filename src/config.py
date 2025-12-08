# ----------- Data paths -------------

DATA_DIR = "data"
RATINGS_FILE = "ratings.csv"
MOVIES_FILE = "movies.csv"
TAGS_FILE = "tags.csv"
LINKS_FILE = "links.csv"


# ---------- Filtering --------------

MIN_RATINGS_PER_MOIVE = 3


# ---------- Split config ----------

TRAIN_RATIO = 0.80 

# ---------- Model config --------

KNN_K = 20
KNN_METRIC = "cosine"


# --------- Recommender config ------

TOP_N = 10