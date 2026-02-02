import numpy as np
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


movies_data = pd.read_csv(r'C:\movie recommndation system\movies.csv')


#pre-proccesing
selected_features = ['genres', 'keywords', 'tagline', 'cast', 'director']


for feature in selected_features:
    movies_data[feature] = movies_data[feature].fillna('')

combined_features = (
    movies_data['genres'] + ' ' +
    movies_data['keywords'] + ' ' +
    movies_data['tagline'] + ' ' +
    movies_data['cast'] + ' ' +
    movies_data['director']
)

#convert to numerical vectors
vectorizer = TfidfVectorizer()
feature = vectorizer.fit_transform(combined_features)

#cosine-similarity - getting similarity scores
similarity = cosine_similarity(feature)

#take input from user
movie_name = input("Enter your favourite movie name: ")

#creates the list
list_of_all_titles = movies_data['title'].tolist()

#find the close match
close_match = difflib.get_close_matches(movie_name, list_of_all_titles)[0]


movie_index = movies_data[movies_data.title == close_match].index[0]

similarity_scores = list(enumerate(similarity[movie_index]))

sorted_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

print("\nMovies recommended for you:\n")

for i, movie in enumerate(sorted_movies[1:11], start=1):
    index = movie[0]
    title = movies_data.iloc[index]['title']
    print(i, ".", title)
