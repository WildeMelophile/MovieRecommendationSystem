import pandas as pd
import numpy as np
import json
import ast
import logging
import os
from datetime import datetime, timedelta
import random

# Configure logging
logging.basicConfig(level=logging.DEBUG)

def parse_json_field(text):
    """
    Parse JSON-like strings in movie data
    """
    if pd.isna(text) or text == '':
        return []
    
    try:
        return json.loads(text)
    except:
        try:
            return ast.literal_eval(text)
        except:
            return []

def extract_genres(genres_json):
    """
    Extract genre names from genres JSON field
    """
    genres = parse_json_field(genres_json)
    return [genre['name'] for genre in genres if 'name' in genre]

def extract_cast(cast_json, limit=5):
    """
    Extract top cast members from cast JSON field
    """
    cast = parse_json_field(cast_json)
    return [member['name'] for member in cast[:limit] if 'name' in member]

def extract_director(crew_json):
    """
    Extract director from crew JSON field
    """
    crew = parse_json_field(crew_json)
    directors = [member['name'] for member in crew if member.get('job') == 'Director']
    return directors[0] if directors else ''

def extract_keywords(keywords_json):
    """
    Extract keywords from keywords JSON field
    """
    keywords = parse_json_field(keywords_json)
    return [keyword['name'] for keyword in keywords if 'name' in keyword]

def load_and_preprocess_data():
    """
    Load and preprocess movies and credits data
    """
    try:
        # Try to find movie files in various locations
        movies_paths = ['tmdb_5000_movies.csv', 'attached_assets/tmdb_5000_movies.csv']
        credits_paths = ['tmdb_5000_credits.csv', 'attached_assets/tmdb_5000_credits.csv']
        
        # Find the first existing movies file
        movies_path = None
        for path in movies_paths:
            try:
                if os.path.exists(path):
                    movies_path = path
                    break
            except:
                continue
        
        # Find the first existing credits file
        credits_path = None
        for path in credits_paths:
            try:
                if os.path.exists(path):
                    credits_path = path
                    break
            except:
                continue
                
        if not movies_path or not credits_path:
            raise FileNotFoundError(f"Could not find movie data files. Looked in: {movies_paths} and {credits_paths}")
        
        # Load CSV files
        movies_df = pd.read_csv(movies_path)
        credits_df = pd.read_csv(credits_path)
        
        # Clean data
        movies_df['id'] = movies_df['id'].astype('int')
        credits_df['movie_id'] = credits_df['movie_id'].astype('int')
        
        # Parse JSON fields in movies_df
        movies_df['genres'] = movies_df['genres'].apply(parse_json_field)
        movies_df['keywords'] = movies_df['keywords'].apply(parse_json_field) if 'keywords' in movies_df.columns else None
        
        # Parse JSON fields in credits_df
        credits_df['cast'] = credits_df['cast'].apply(parse_json_field)
        credits_df['crew'] = credits_df['crew'].apply(parse_json_field)
        
        # Extract additional fields for movies_df
        movies_df['genres_list'] = movies_df['genres'].apply(lambda x: [g['name'] for g in x if 'name' in g])
        
        if 'keywords' in movies_df.columns:
            movies_df['keywords_list'] = movies_df['keywords'].apply(lambda x: [k['name'] for k in x if 'name' in k])
        
        # Convert release_date to datetime
        movies_df['release_date'] = pd.to_datetime(movies_df['release_date'], errors='coerce')
        
        logging.info(f"Loaded {len(movies_df)} movies and {len(credits_df)} credits entries")
        
        return movies_df, credits_df
    
    except Exception as e:
        logging.error(f"Error loading data: {str(e)}")
        # Create minimal dataframes if loading fails
        columns = ['id', 'title', 'overview', 'genres', 'release_date', 'vote_average', 
                   'vote_count', 'popularity', 'budget', 'revenue', 'runtime']
        movies_df = pd.DataFrame(columns=columns)
        credits_df = pd.DataFrame(columns=['movie_id', 'title', 'cast', 'crew'])
        return movies_df, credits_df

def generate_sample_ratings(movies_df, num_users=50, min_ratings=10, max_ratings=50):
    """
    Generate sample ratings data for testing
    """
    np.random.seed(42)  # For reproducibility
    
    if movies_df.empty:
        return pd.DataFrame(columns=['user_id', 'movie_id', 'rating'])
    
    # Get movie IDs
    movie_ids = movies_df['id'].tolist()
    
    # Generate ratings
    ratings_data = []
    
    for user_id in range(1, num_users + 1):
        # Each user rates between min_ratings and max_ratings movies
        num_ratings = np.random.randint(min_ratings, min(max_ratings, len(movie_ids)))
        movies_to_rate = np.random.choice(movie_ids, size=num_ratings, replace=False)
        
        for movie_id in movies_to_rate:
            # Generate a rating between 0.5 and 5.0 with 0.5 increments
            rating = np.round(np.random.uniform(0.5, 5.0) * 2) / 2
            ratings_data.append({'user_id': user_id, 'movie_id': movie_id, 'rating': rating})
    
    ratings_df = pd.DataFrame(ratings_data)
    logging.info(f"Generated {len(ratings_df)} sample ratings for {num_users} users")
    
    return ratings_df

def generate_sample_users(ratings_df, max_friends=5):
    """
    Generate sample user data with friends for testing
    """
    if ratings_df.empty:
        return pd.DataFrame(columns=['user_id', 'username', 'email', 'join_date', 'friends'])
    
    # Get unique user IDs from ratings
    user_ids = ratings_df['user_id'].unique()
    
    # Generate user data
    users_data = []
    
    for user_id in user_ids:
        username = f"user{user_id}"
        email = f"{username}@example.com"
        
        # Generate a random join date in the last 2 years
        days_ago = np.random.randint(1, 365 * 2)
        join_date = (datetime.now() - timedelta(days=days_ago)).strftime('%Y-%m-%d')
        
        # Generate random friends (other users)
        num_friends = np.random.randint(0, min(max_friends, len(user_ids) - 1))
        potential_friends = [uid for uid in user_ids if uid != user_id]
        friends = np.random.choice(potential_friends, size=min(num_friends, len(potential_friends)), replace=False).tolist()
        
        users_data.append({
            'user_id': user_id,
            'username': username,
            'email': email,
            'join_date': join_date,
            'friends': friends
        })
    
    users_df = pd.DataFrame(users_data)
    logging.info(f"Generated {len(users_df)} sample users")
    
    return users_df