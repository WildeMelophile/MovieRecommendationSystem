import json
import pandas as pd
import numpy as np
import ast
import logging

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

def get_movie_metadata(movie_row):
    """
    Extract and format movie metadata for display
    """
    genres = extract_genres(movie_row.get('genres', '[]'))
    cast = extract_cast(movie_row.get('cast', '[]'))
    
    metadata = {
        'id': movie_row.get('id'),
        'title': movie_row.get('title', ''),
        'overview': movie_row.get('overview', ''),
        'genres': genres,
        'release_date': movie_row.get('release_date', ''),
        'vote_average': movie_row.get('vote_average', 0),
        'vote_count': movie_row.get('vote_count', 0),
        'popularity': movie_row.get('popularity', 0),
        'cast': cast,
        'budget': movie_row.get('budget', 0),
        'revenue': movie_row.get('revenue', 0),
        'runtime': movie_row.get('runtime', 0),
        'tagline': movie_row.get('tagline', ''),
    }
    
    return metadata

def format_movie_data(movies_df, movie_id):
    """
    Format movie data for a specific movie
    """
    if movie_id not in movies_df['id'].values:
        logging.warning(f"Movie ID {movie_id} not found in the dataset")
        return {}
    
    movie_row = movies_df[movies_df['id'] == movie_id].iloc[0]
    return get_movie_metadata(movie_row)

def get_movie_recommendations(recommender, movie_id, n=10):
    """
    Get movie recommendations using a recommender
    """
    try:
        movie_ids = recommender.recommend(movie_id, n=n)
        return movie_ids
    except Exception as e:
        logging.error(f"Error getting recommendations for movie {movie_id}: {str(e)}")
        return []
