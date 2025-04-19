import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG)

class ContentBasedRecommender:
    """
    Content-based movie recommender using TF-IDF vectorization
    """
    def __init__(self, movies_df, credits_df):
        self.movies_df = movies_df
        self.credits_df = credits_df
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.indices = None
        self._prepare_data()
    
    def _prepare_data(self):
        """
        Prepare data for content-based recommendations
        """
        # Merge dataframes if needed
        if 'id' in self.movies_df.columns and 'id' in self.credits_df.columns:
            self.movies_df = self.movies_df.merge(self.credits_df, on='id')
        
        # Extract features
        self.movies_df['genres_str'] = self.movies_df['genres'].apply(self._extract_names)
        
        # For cast, get only the top 3 actors
        self.movies_df['cast_str'] = self.movies_df['cast'].apply(
            lambda x: ' '.join([cast_member['name'] for cast_member in x[:3]]) if isinstance(x, list) else '')
        
        # For crew, get the director
        self.movies_df['director'] = self.movies_df['crew'].apply(self._get_director)
        
        # Create a soup of features
        self.movies_df['soup'] = (
            self.movies_df['overview'].fillna('') + ' ' +
            self.movies_df['genres_str'].fillna('') + ' ' +
            self.movies_df['cast_str'].fillna('') + ' ' +
            self.movies_df['director'].fillna('')
        )
        
        # Create TF-IDF matrix
        tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(self.movies_df['soup'])
        
        # Compute cosine similarity
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        
        # Create a mapping from movie ID to index
        self.indices = pd.Series(self.movies_df.index, index=self.movies_df['id']).drop_duplicates()
        
        logging.info("Content-based recommender initialized")
    
    def _extract_names(self, entities):
        """
        Extract names from a list of entities
        """
        if isinstance(entities, list):
            return ' '.join([entity['name'] for entity in entities if 'name' in entity])
        return ''
    
    def _get_director(self, crew):
        """
        Get the director from crew list
        """
        if isinstance(crew, list):
            directors = [member['name'] for member in crew if member.get('job') == 'Director']
            return ' '.join(directors)
        return ''
    
    def recommend(self, movie_id, n=10):
        """
        Recommend movies similar to the given movie ID
        """
        # Get the index of the movie
        idx = self.indices.get(movie_id, -1)
        if idx == -1:
            logging.warning(f"Movie ID {movie_id} not found in the dataset")
            return []
        
        # Get similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort movies by similarity score
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N most similar movies (excluding the input movie)
        sim_scores = sim_scores[1:n+1]
        
        # Get movie indices
        movie_indices = [i[0] for i in sim_scores]
        
        # Return movie IDs
        return self.movies_df.iloc[movie_indices]['id'].tolist()


class CollaborativeRecommender:
    """
    Simplified collaborative filtering movie recommender
    """
    def __init__(self, ratings_df):
        self.ratings_df = ratings_df
        self.user_movie_matrix = None
        self.similarity_matrix = None
        self._prepare_model()
    
    def _prepare_model(self):
        """
        Prepare and create a simple user-item matrix
        """
        try:
            # Create a user-item matrix
            self.user_movie_matrix = self.ratings_df.pivot_table(
                index='user_id', 
                columns='movie_id', 
                values='rating'
            ).fillna(0)
            
            # Create a user similarity matrix
            self.similarity_matrix = pd.DataFrame(
                cosine_similarity(self.user_movie_matrix),
                index=self.user_movie_matrix.index,
                columns=self.user_movie_matrix.index
            )
            
            logging.info("Collaborative recommender initialized")
        except Exception as e:
            logging.error(f"Error preparing collaborative recommender: {str(e)}")
            # Initialize with empty dataframes if there's an error
            self.user_movie_matrix = pd.DataFrame()
            self.similarity_matrix = pd.DataFrame()
    
    def recommend(self, user_id, n=10):
        """
        Recommend movies for a user based on collaborative filtering
        """
        if self.user_movie_matrix.empty or user_id not in self.user_movie_matrix.index:
            logging.warning(f"User ID {user_id} not found in user-movie matrix")
            # Fall back to popular movies if user is not found
            top_movies = self.ratings_df.groupby('movie_id')['rating'].mean().sort_values(ascending=False)
            return top_movies.index[:n].tolist()
        
        # Get user's rated movies
        user_ratings = self.user_movie_matrix.loc[user_id]
        user_rated_movies = user_ratings[user_ratings > 0].index.tolist()
        
        # Find movies not rated by the user
        all_movies = self.user_movie_matrix.columns.tolist()
        movies_to_predict = [m for m in all_movies if m not in user_rated_movies]
        
        # Get similar users
        if user_id in self.similarity_matrix.index:
            similar_users = self.similarity_matrix[user_id].sort_values(ascending=False)[1:11].index
        else:
            logging.warning(f"User ID {user_id} not found in similarity matrix")
            similar_users = []
        
        if len(similar_users) == 0:
            # Fall back to popular movies if no similar users
            top_movies = self.ratings_df.groupby('movie_id')['rating'].mean().sort_values(ascending=False)
            return top_movies.index[:n].tolist()
        
        # Get recommendations from similar users
        recommendations = {}
        
        for movie_id in movies_to_predict:
            movie_ratings = []
            for similar_user in similar_users:
                if similar_user in self.user_movie_matrix.index:
                    rating = self.user_movie_matrix.loc[similar_user, movie_id]
                    if rating > 0:
                        similarity = self.similarity_matrix.loc[user_id, similar_user]
                        movie_ratings.append(rating * similarity)
            
            if movie_ratings:
                recommendations[movie_id] = sum(movie_ratings) / len(movie_ratings)
        
        # Sort by predicted rating
        sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        recommended_movies = [movie_id for movie_id, _ in sorted_recommendations[:n]]
        
        # If not enough recommendations, add popular movies
        if len(recommended_movies) < n:
            top_movies = self.ratings_df.groupby('movie_id')['rating'].mean().sort_values(ascending=False)
            additional_movies = [m for m in top_movies.index if m not in recommended_movies]
            recommended_movies.extend(additional_movies[:n-len(recommended_movies)])
        
        return recommended_movies[:n]


class SocialRecommender:
    """
    Social-based movie recommender using friends' ratings
    """
    def __init__(self, ratings_df, users_df):
        self.ratings_df = ratings_df
        self.users_df = users_df
    
    def recommend(self, user_id, n=10):
        """
        Recommend movies liked by friends but not watched by the user
        """
        # Get the user's friends
        if user_id not in self.users_df['user_id'].values:
            logging.warning(f"User ID {user_id} not found in users dataset")
            return []
        
        user_row = self.users_df[self.users_df['user_id'] == user_id].iloc[0]
        friends = user_row['friends']
        
        if not friends:
            logging.info(f"User {user_id} has no friends")
            return []
        
        # Get movies rated by the user
        user_movies = set(self.ratings_df[self.ratings_df['user_id'] == user_id]['movie_id'].tolist())
        
        # Get movies highly rated by friends (rating >= 4)
        friend_ratings = self.ratings_df[
            (self.ratings_df['user_id'].isin(friends)) & 
            (self.ratings_df['rating'] >= 4.0)
        ]
        
        if friend_ratings.empty:
            logging.info(f"No highly rated movies from friends of user {user_id}")
            return []
        
        # Group by movie and get average rating
        friend_movie_ratings = friend_ratings.groupby('movie_id')['rating'].mean().reset_index()
        friend_movie_ratings = friend_movie_ratings.sort_values('rating', ascending=False)
        
        # Filter out movies already watched by the user
        recommended_movies = [
            movie_id for movie_id in friend_movie_ratings['movie_id'].tolist()
            if movie_id not in user_movies
        ]
        
        return recommended_movies[:n]


class HybridRecommender:
    """
    Hybrid recommender combining content-based, collaborative, and social recommendations
    """
    def __init__(self, content_recommender, collaborative_recommender, social_recommender):
        self.content_recommender = content_recommender
        self.collaborative_recommender = collaborative_recommender
        self.social_recommender = social_recommender
    
    def recommend(self, user_id, movie_id=None, n=10):
        """
        Generate hybrid recommendations
        """
        # Get recommendations from each recommender
        content_recommendations = []
        if movie_id:
            try:
                content_recommendations = self.content_recommender.recommend(movie_id, n=n)
            except Exception as e:
                logging.error(f"Error getting content recommendations: {str(e)}")
                content_recommendations = []
        
        try:
            collaborative_recommendations = self.collaborative_recommender.recommend(user_id, n=n)
        except Exception as e:
            logging.error(f"Error getting collaborative recommendations: {str(e)}")
            collaborative_recommendations = []
        
        try:
            social_recommendations = self.social_recommender.recommend(user_id, n=n)
        except Exception as e:
            logging.error(f"Error getting social recommendations: {str(e)}")
            social_recommendations = []
        
        # Combine recommendations with weights
        # Use a weighted scoring approach
        scored_movies = {}
        
        # Weight for content-based: 0.3
        for i, movie_id in enumerate(content_recommendations):
            score = (n - i) / n * 0.3
            scored_movies[movie_id] = scored_movies.get(movie_id, 0) + score
        
        # Weight for collaborative: 0.5
        for i, movie_id in enumerate(collaborative_recommendations):
            score = (n - i) / n * 0.5
            scored_movies[movie_id] = scored_movies.get(movie_id, 0) + score
        
        # Weight for social: 0.2
        for i, movie_id in enumerate(social_recommendations):
            score = (n - i) / n * 0.2
            scored_movies[movie_id] = scored_movies.get(movie_id, 0) + score
        
        # Sort by score
        sorted_movies = sorted(scored_movies.items(), key=lambda x: x[1], reverse=True)
        
        # If no recommendations were generated, return popular movies
        if len(sorted_movies) < n:
            try:
                popular_movies = self.collaborative_recommender.ratings_df.groupby('movie_id')['rating'].mean().sort_values(ascending=False)
                additional_movies = [m for m in popular_movies.index if m not in [m for m, _ in sorted_movies]]
                for i, movie_id in enumerate(additional_movies[:n-len(sorted_movies)]):
                    sorted_movies.append((movie_id, 0))
            except Exception as e:
                logging.error(f"Error getting popular movies: {str(e)}")
        
        # Return top N movie IDs
        return [movie_id for movie_id, _ in sorted_movies[:n]]
