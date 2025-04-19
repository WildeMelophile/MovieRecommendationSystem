from flask_login import UserMixin
from datetime import datetime

class User(UserMixin):
    """
    User class for Flask-Login
    """
    def __init__(self, user_id, username, email, password_hash):
        self.id = user_id
        self.username = username
        self.email = email
        self.password_hash = password_hash
        self.join_date = datetime.now()
    
    def get_id(self):
        return str(self.id)
    
    def __repr__(self):
        return f'<User {self.username}>'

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

class Rating:
    """
    Rating model class to represent user ratings
    """
    def __init__(self, user_id, movie_id, rating, timestamp=None):
        self.user_id = user_id
        self.movie_id = movie_id
        self.rating = rating
        self.timestamp = timestamp or datetime.now()
