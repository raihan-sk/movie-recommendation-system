import streamlit as st
import pickle
import requests

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------
# TMDB API KEY
# -----------------------------
API_KEY = "9af5032b59105d16af6d67dff5f123b9"

# -----------------------------
# LOAD DATA
# -----------------------------
movies = pickle.load(open("movies.pkl", "rb"))
similarity = pickle.load(open("similarity.pkl", "rb"))

# -----------------------------
# FETCH POSTER USING MOVIE TITLE
# -----------------------------
def fetch_poster(movie_title):
    try:
        url = "https://api.themoviedb.org/3/search/movie"

        params = {
            "api_key": API_KEY,
            "query": movie_title
        }

        response = requests.get(url, params=params, timeout=10)

        if response.status_code != 200:
            return "https://via.placeholder.com/300x450?text=No+Poster"

        data = response.json()

        if (
            "results" in data
            and len(data["results"]) > 0
            and data["results"][0]["poster_path"]
        ):
            return (
                "https://image.tmdb.org/t/p/w500"
                + data["results"][0]["poster_path"]
            )

    except Exception:
        pass

    return "https://via.placeholder.com/300x450?text=No+Poster"


# -----------------------------
# RECOMMEND MOVIES
# -----------------------------
def recommend(movie):

    movie_index = movies[movies["title"] == movie].index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    recommended_movies = []
    recommended_posters = []

    for item in movie_list:

        title = movies.iloc[item[0]].title

        recommended_movies.append(title)
        recommended_posters.append(fetch_poster(title))

    return recommended_movies, recommended_posters


# -----------------------------
# UI
# -----------------------------
st.title("🎬 Movie Recommendation System")

selected_movie = st.selectbox(
    "Select Movie",
    movies["title"].values
)

if st.button("🎥 Recommend"):

    names, posters = recommend(selected_movie)

    cols = st.columns(5)

    for i in range(5):
        with cols[i]:
            st.image(posters[i], width=200)
            st.markdown(
                f"<div style='text-align:center;font-weight:bold'>{names[i]}</div>",
                unsafe_allow_html=True
            )