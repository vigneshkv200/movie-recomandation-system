import streamlit as st
import pickle
import requests

# -----------------------------
# Load Saved Data
# -----------------------------
movies = pickle.load(open("movies.pkl", "rb"))
similarity = pickle.load(open("similarity.pkl", "rb"))

# -----------------------------
# TMDB API KEY
# -----------------------------
API_KEY = "YOUR_API_KEY_HERE"


# -----------------------------
# Fetch Poster
# -----------------------------
def fetch_poster(movie_id):

    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&language=en-US"

    data = requests.get(url).json()

    poster_path = data["poster_path"]

    full_path = "https://image.tmdb.org/t/p/w500/" + poster_path

    return full_path


# -----------------------------
# Recommend Function
# -----------------------------
def recommend(movie):

    index = movies[movies["title"] == movie].index[0

    distances = similarity[index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    recommended_posters = []
    google_links = []

    for i in movie_list:

        movie_id = movies.iloc[i[0]].movie_id
        title = movies.iloc[i[0]].title

        recommended_movies.append(title)
        recommended_posters.append(fetch_poster(movie_id))

        google_links.append(
            f"https://www.google.com/search?q={title}+movie"
        )

    return recommended_movies, recommended_posters, google_links


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")

st.title("🎬 Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a Movie",
    movies["title"].values
)

if st.button("Recommend"):

    names, posters, links = recommend(selected_movie)

    col1, col2, col3, col4, col5 = st.columns(5)

    cols = [col1, col2, col3, col4, col5]

    for i in range(5):
        with cols[i]:
            st.image(posters[i])
            st.write(names[i])
            st.markdown(
                f"[🔎 View on Google]({links[i]})"
            )