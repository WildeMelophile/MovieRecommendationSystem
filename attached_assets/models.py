import json
from datetime import datetime

class Movie:
    """
    Movie model class to represent movie data
    """
    def __init__(self, id, title, overview, genres, release_date=None, popularity=0,
                 vote_average=0, vote_count=0, budget=0, revenue=0, runtime=0, 
                 poster_path=None, cast=None, crew=None, keywords=None):
        self.id = id
        self.title = title
        self.overview = overview
        self.genres = genres if genres else []
        self.release_date = release_date
        self.popularity = popularity
        self.vote_average = vote_average
        self.vote_count = vote_count
        self.budget = budget
        self.revenue = revenue
        self.runtime = runtime
        self.poster_path = poster_path
        self.cast = cast if cast else []
        self.crew = crew if crew else []
        self.keywords = keywords if keywords else []
    
    @classmethod
    def from_dataframe_row(cls, movie_row, credits_row=None):
        """
        Create a Movie object from a dataframe row
        """
        genres = json.loads(movie_row.get('genres', '[]')) if isinstance(movie_row.get('genres'), str) else []
        cast = json.loads(credits_row.get('cast', '[]')) if credits_row is not None and isinstance(credits_row.get('cast'), str) else []
        crew = json.loads(credits_row.get('crew', '[]')) if credits_row is not None and isinstance(credits_row.get('crew'), str) else []
        keywords = json.loads(movie_row.get('keywords', '[]')) if isinstance(movie_row.get('keywords'), str) else []
        
        return cls(
            id=movie_row.get('id'),
            title=movie_row.get('title'),
            overview=movie_row.get('overview'),
            genres=genres,
            release_date=movie_row.get('release_date'),
            popularity=movie_row.get('popularity'),
            vote_average=movie_row.get('vote_average'),
            vote_count=movie_row.get('vote_count'),
            budget=movie_row.get('budget'),
            revenue=movie_row.get('revenue'),
            runtime=movie_row.get('runtime'),
            poster_path=movie_row.get('poster_path'),
            cast=cast,
            crew=crew,
            keywords=keywords
        )
    
    def to_dict(self):
        """
        Convert Movie object to dictionary
        """
        return {
            'id': self.id,
            'title': self.title,
            'overview': self.overview,
            'genres': self.genres,
            'release_date': self.release_date,
            'popularity': self.popularity,
            'vote_average': self.vote_average,
            'vote_count': self.vote_count,
            'budget': self.budget,
            'revenue': self.revenue,
            'runtime': self.runtime,
            'poster_path': self.poster_path,
            'cast': self.cast,
            'crew': self.crew,
            'keywords': self.keywords
        }

class User:
    """
    User model class to represent user data
    """
    def __init__(self, user_id, username, email=None, join_date=None, friends=None):
        self.user_id = user_id
        self.username = username
        self.email = email
        self.join_date = join_date or datetime.now()
        self.friends = friends if friends else []
    
    def to_dict(self):
        """
        Convert User object to dictionary
        """
        return {
            'user_id': self.user_id,
            'username': self.username,
            'email': self.email,
            'join_date': self.join_date,
            'friends': self.friends
        }

class Rating:
    """
    Rating model class to represent user ratings
    """
    def __init__(self, user_id, movie_id, rating, timestamp=None):
        self.user_id = user_id
        self.movie_id = movie_id
        self.rating = rating
        self.timestamp = timestamp or datetime.now()
    
    def to_dict(self):
        """
        Convert Rating object to dictionary
        """
        return {
            'user_id': self.user_id,
            'movie_id': self.movie_id,
            'rating': self.rating,
            'timestamp': self.timestamp
        }
