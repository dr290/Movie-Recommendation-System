import streamlit as st
import pickle
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Function to regenerate the pickle files if missing
def regenerate_pickles():
    # Load your raw movie dataset (update path accordingly)
    df = pd.read_csv('dataset/movies_metadata.csv')
    df['overview'] = df['overview'].fillna('')

    # Save movie dictionary (only relevant columns)
    movie_dict = df[['title', 'overview']]
    with open('movie_dict.pkl', 'wb') as f:
        pickle.dump(movie_dict.to_dict(), f)

    # Compute TF-IDF matrix and similarity
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['overview'])
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # Save similarity matrix
    with open('similarity.pkl', 'wb') as f:
        pickle.dump(similarity_matrix, f)

    print("Pickle files regenerated successfully!")

# Check if pickle files exist, else regenerate
if not (os.path.exists('movie_dict.pkl') and os.path.exists('similarity.pkl')):
    st.info("Generating recommendation data, please wait...")
    regenerate_pickles()
    st.success("Data generated successfully!")

# Load the data
movies_dict = pickle.load(open('movie_dict.pkl', 'rb'))
movies = pd.DataFrame(movies_dict)
similarity = pickle.load(open('similarity.pkl', 'rb'))

# Recommendation function
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    recommended_movies = []
    for i in movies_list:
        recommended_movies.append(movies.iloc[i[0]].title)
    return recommended_movies

# Streamlit UI
st.title('MOVIE RECOMMENDATION SYSTEM')

selected_movie_name = st.selectbox('Select a movie:', movies['title'].values)

if st.button('Recommend'):
    recommendations = recommend(selected_movie_name)
    st.write("Recommended Movies:")
    for rec in recommendations:
        st.write(f"- {rec}")
