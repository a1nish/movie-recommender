import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap" rel="stylesheet">

<style>
html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.main {
    background-color: #0E1117;
    color: white;
}

.movie-card {
    background-color: #161B22;
    padding: 18px;
    border-radius: 14px;
    margin-bottom: 25px;
    text-align: center;
    transition: 0.3s;
    box-shadow: 0 4px 12px rgba(0,0,0,0.4);
}

.movie-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 10px 30px rgba(229,9,20,0.35);
}

.rating {
    color: #FFD700;
    font-weight: 600;
    font-size: 16px;
}

.genre {
    color: #9BA3AF;
    font-size: 14px;
}

.stButton>button {
    background-color: #E50914;
    color: white;
    border-radius: 10px;
    font-weight: 600;
    border: none;
    padding: 10px 22px;
}

.stButton>button:hover {
    background-color: #ff2e2e;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("movies.csv")
    df.fillna("", inplace=True)

    df["combined_features"] = (
        df["genres"] + " " +
        df["keywords"] + " " +
        df["cast"] + " " +
        df["director"] + " " +
        df["overview"]
    )
    return df

df = load_data()

# -----------------------------
# SIMILARITY
# -----------------------------
@st.cache_resource
def compute_similarity(data):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(data["combined_features"])
    similarity = cosine_similarity(matrix)
    return similarity

similarity_matrix = compute_similarity(df)

# -----------------------------
# OMDb Poster Function
# -----------------------------
def fetch_poster(movie_title):
    api_key = "37e52b58"

    url = f"http://www.omdbapi.com/?apikey={api_key}&t={movie_title}"
    data = requests.get(url).json()

    if data["Response"] == "True":
        return data["Poster"]
    return None

# -----------------------------
# Recommend Function
# -----------------------------
def recommend(movie_title, n=6):
    idx = df[df["title"] == movie_title].index[0]
    scores = list(enumerate(similarity_matrix[idx]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

    movies = []
    for i in sorted_scores[1:n+1]:
        row = df.iloc[i[0]]
        movies.append({
            "title": row["title"],
            "rating": row["vote_average"],
            "genre": row["genres"],
            "score": round(i[1] * 100, 2)
        })
    return movies

# -----------------------------
# MAIN UI
# -----------------------------
st.title("🎬 Movie Recommendation System")
st.caption("Find movies you'll love 🍿")

selected_movie = st.selectbox("Choose a Movie", df["title"].values)
num_recs = st.slider("Recommendations", 1, 12, 6)

# -----------------------------
# Selected Movie Section
# -----------------------------
movie_data = df[df["title"] == selected_movie].iloc[0]
poster_main = fetch_poster(selected_movie)

st.markdown("### 🎥 Selected Movie")

col1, col2 = st.columns([1, 3])

with col1:
    if poster_main and poster_main != "N/A":
        st.image(poster_main, width=220)  # ⭐ LARGER

with col2:
    st.markdown(f"""
    <div class="movie-card">
        <h3>{movie_data['title']}</h3>
        <p>{movie_data['overview']}</p>
        <p><b>Director:</b> {movie_data['director']}</p>
    </div>
    """, unsafe_allow_html=True)

# -----------------------------
# Recommend Button
# -----------------------------
if st.button("🎯 Recommend"):
    with st.spinner("Finding similar movies... 🍿"):
        recs = recommend(selected_movie, num_recs)

    st.subheader("✨ Recommended Movies")

    cols = st.columns(3)

    for idx, movie in enumerate(recs):
        poster = fetch_poster(movie["title"])

        with cols[idx % 3]:
            st.markdown('<div class="movie-card">', unsafe_allow_html=True)

            if poster and poster != "N/A":
                st.image(poster, width=180)  # ⭐ LARGER POSTER

            st.markdown(f"**🎬 {movie['title']}**")
            st.markdown(f"<div class='rating'>⭐ {movie['rating']}</div>", unsafe_allow_html=True)
            st.markdown(f"🎯 Match: {movie['score']}%")
            st.markdown(f"<div class='genre'>🎭 {movie['genre']}</div>", unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# Top Rated Section
# -----------------------------
st.markdown("---")
st.subheader("🏆 Top Rated Movies")

top_rated = df.sort_values("vote_average", ascending=False).head(6)

cols = st.columns(3)

for idx, row in enumerate(top_rated.iterrows()):
    movie = row[1]
    poster = fetch_poster(movie["title"])

    with cols[idx % 3]:
        st.markdown('<div class="movie-card">', unsafe_allow_html=True)

        if poster and poster != "N/A":
            st.image(poster, width=180)

        st.markdown(f"**🎬 {movie['title']}**")
        st.markdown(f"<div class='rating'>⭐ {movie['vote_average']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='genre'>🎭 {movie['genres']}</div>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)