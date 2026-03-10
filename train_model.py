# ==========================================
# Movie Recommendation System - Model Build
# ==========================================

import pandas as pd
import numpy as np
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle


# ------------------------------------------
# 1. Load Dataset
# ------------------------------------------
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")


# ------------------------------------------
# 2. Merge datasets
# ------------------------------------------
movies = movies.merge(credits, on="title")


# ------------------------------------------
# 3. Select required columns
# ------------------------------------------
movies = movies[
    [
        "movie_id",
        "title",
        "overview",
        "genres",
        "keywords",
        "cast",
        "crew",
    ]
]


# ------------------------------------------
# 4. Remove missing values
# ------------------------------------------
movies.dropna(inplace=True)


# ------------------------------------------
# 5. Helper Functions
# ------------------------------------------

# Extract names from JSON columns
def convert(text):
    L = []
    for i in ast.literal_eval(text):
        L.append(i["name"])
    return L


# Extract first 3 actors
def convert_cast(text):
    L = []
    counter = 0
    for i in ast.literal_eval(text):
        if counter != 3:
            L.append(i["name"])
            counter += 1
        else:
            break
    return L


# Extract director name
def fetch_director(text):
    L = []
    for i in ast.literal_eval(text):
        if i["job"] == "Director":
            L.append(i["name"])
            break
    return L


# ------------------------------------------
# 6. Apply Transformations
# ------------------------------------------
movies["genres"] = movies["genres"].apply(convert)
movies["keywords"] = movies["keywords"].apply(convert)
movies["cast"] = movies["cast"].apply(convert_cast)
movies["crew"] = movies["crew"].apply(fetch_director)

movies["overview"] = movies["overview"].apply(lambda x: x.split())


# ------------------------------------------
# 7. Remove spaces
# ------------------------------------------
movies["genres"] = movies["genres"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["keywords"] = movies["keywords"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["cast"] = movies["cast"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)

movies["crew"] = movies["crew"].apply(
    lambda x: [i.replace(" ", "") for i in x]
)


# ------------------------------------------
# 8. Create TAGS column
# ------------------------------------------
movies["tags"] = (
    movies["overview"]
    + movies["genres"]
    + movies["keywords"]
    + movies["cast"]
    + movies["crew"]
)


# ------------------------------------------
# 9. Final Dataset
# ------------------------------------------
new_df = movies[["movie_id", "title", "tags"]]

new_df["tags"] = new_df["tags"].apply(lambda x: " ".join(x))
new_df["tags"] = new_df["tags"].apply(lambda x: x.lower())


# ------------------------------------------
# 10. Text Vectorization
# ------------------------------------------
cv = CountVectorizer(
    max_features=5000,
    stop_words="english"
)

vectors = cv.fit_transform(new_df["tags"]).toarray()


# ------------------------------------------
# 11. Cosine Similarity
# ------------------------------------------
similarity = cosine_similarity(vectors)


# ------------------------------------------
# 12. Save Model Files
# ------------------------------------------
pickle.dump(new_df, open("movies.pkl", "wb"))
pickle.dump(similarity, open("similarity.pkl", "wb"))

print(" Model training complete!")
print(" movies.pkl saved")
print(" similarity.pkl saved")