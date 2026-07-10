import pandas as pd
import ast
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load datasets
movies = pd.read_csv("data/tmdb_5000_movies.csv")
credits = pd.read_csv("data/tmdb_5000_credits.csv")

# Merge datasets
movies = movies.merge(credits, on="title")

# Keep useful columns
movies = movies[['movie_id','title','overview','genres','keywords','cast','crew']]

# Remove missing values
movies.dropna(inplace=True)


# Convert JSON string to list of names
def convert(text):
    result = []
    for item in ast.literal_eval(text):
        result.append(item['name'])
    return result


movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)


# Keep only top 3 cast members
def convert_cast(text):
    result = []
    counter = 0
    for item in ast.literal_eval(text):
        if counter != 3:
            result.append(item['name'])
            counter += 1
        else:
            break
    return result


movies['cast'] = movies['cast'].apply(convert_cast)


# Get director
def fetch_director(text):
    result = []
    for item in ast.literal_eval(text):
        if item['job'] == 'Director':
            result.append(item['name'])
    return result


movies['crew'] = movies['crew'].apply(fetch_director)


# Convert overview to words
movies['overview'] = movies['overview'].apply(lambda x: x.split())


# Remove spaces
for feature in ['genres', 'keywords', 'cast', 'crew']:
    movies[feature] = movies[feature].apply(
        lambda x: [i.replace(" ", "") for i in x]
    )


# Create tags
movies['tags'] = (
    movies['overview']
    + movies['genres']
    + movies['keywords']
    + movies['cast']
    + movies['crew']
)

new_df = movies[['movie_id', 'title', 'tags']]

new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))
new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())


# TF-IDF
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')

vectors = tfidf.fit_transform(new_df['tags']).toarray()

# Cosine Similarity
similarity = cosine_similarity(vectors)

# Save files
pickle.dump(new_df, open("movies.pkl", "wb"))
pickle.dump(similarity, open("similarity.pkl", "wb"))

print("✅ Model created successfully!")