import os
import logging
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_login import LoginManager, login_required, login_user, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from data_processor import load_and_preprocess_data, generate_sample_ratings, generate_sample_users
from recommender import ContentBasedRecommender, CollaborativeRecommender, SocialRecommender, HybridRecommender
from models import User, Movie, Rating
from forms import LoginForm, RegistrationForm, SearchForm, RatingForm

# Configure logging
logging.basicConfig(level=logging.DEBUG)

# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "movie_recommendation_secret")

# Initialize Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Global variables for data and recommenders
movies_df = None
credits_df = None
ratings_df = None
users_df = None
content_recommender = None
collaborative_recommender = None
social_recommender = None
hybrid_recommender = None

# In-memory database for users, ratings, etc.
users_db = {}
ratings_db = []
friends_db = {}

@login_manager.user_loader
def load_user(user_id):
    return users_db.get(int(user_id))

def initialize_data():
    global movies_df, credits_df, ratings_df, users_df
    global content_recommender, collaborative_recommender, social_recommender, hybrid_recommender
    
    try:
        logging.info("Loading movie and credits data...")
        # Load and preprocess data
        movies_df, credits_df = load_and_preprocess_data()
        
        logging.info("Generating sample ratings and users...")
        # Generate sample ratings and users data
        ratings_df = generate_sample_ratings(movies_df)
        users_df = generate_sample_users(ratings_df)
        
        logging.info("Initializing recommendation engines...")
        # Initialize recommenders
        content_recommender = ContentBasedRecommender(movies_df, credits_df)
        collaborative_recommender = CollaborativeRecommender(ratings_df)
        social_recommender = SocialRecommender(ratings_df, users_df)
        hybrid_recommender = HybridRecommender(
            content_recommender, 
            collaborative_recommender, 
            social_recommender
        )
        
        logging.info("Setting up in-memory user database...")
        # Create sample users for the in-memory database
        for _, user_row in users_df.iterrows():
            user_id = user_row['user_id']
            username = f"user{user_id}"
            email = f"user{user_id}@example.com"
            password = generate_password_hash(f"{username}@123")
            
            user = User(user_id, username, email, password)
            users_db[user_id] = user
            friends_db[user_id] = user_row['friends']
        
        logging.info("Setting up ratings database...")
        # Add user ratings to the in-memory database
        for _, rating_row in ratings_df.iterrows():
            user_id = rating_row['user_id']
            movie_id = rating_row['movie_id']
            rating_value = rating_row['rating']
            
            rating = Rating(user_id, movie_id, rating_value)
            ratings_db.append(rating)
        
        # Add admin user for easy access
        admin_id = max(users_db.keys() or [0]) + 1
        admin_user = User(admin_id, "admin", "admin@example.com", generate_password_hash("admin@123"))
        users_db[admin_id] = admin_user
        friends_db[admin_id] = []
        
        logging.info("Data and recommenders initialized successfully!")
    except Exception as e:
        logging.error(f"Error during data initialization: {str(e)}")
        
        # Create empty or minimal dataframes if loading fails
        if movies_df is None:
            movies_df = pd.DataFrame(columns=['id', 'title', 'overview', 'genres', 'release_date', 'vote_average', 
                                            'vote_count', 'popularity', 'budget', 'revenue', 'runtime'])
            logging.warning("Created empty movies dataframe")
            
        if credits_df is None:
            credits_df = pd.DataFrame(columns=['movie_id', 'title', 'cast', 'crew'])
            logging.warning("Created empty credits dataframe")
            
        if ratings_df is None:
            ratings_df = pd.DataFrame(columns=['user_id', 'movie_id', 'rating'])
            logging.warning("Created empty ratings dataframe")
            
        if users_df is None:
            users_df = pd.DataFrame(columns=['user_id', 'username', 'email', 'join_date', 'friends'])
            logging.warning("Created empty users dataframe")
            
        # Create dummy recommenders if needed
        if content_recommender is None:
            content_recommender = ContentBasedRecommender(movies_df, credits_df)
            logging.warning("Created minimal content recommender")
            
        if collaborative_recommender is None:
            collaborative_recommender = CollaborativeRecommender(ratings_df)
            logging.warning("Created minimal collaborative recommender")
            
        if social_recommender is None:
            social_recommender = SocialRecommender(ratings_df, users_df)
            logging.warning("Created minimal social recommender")
            
        if hybrid_recommender is None:
            hybrid_recommender = HybridRecommender(content_recommender, collaborative_recommender, social_recommender)
            logging.warning("Created minimal hybrid recommender")
            
        # Create admin user for testing
        admin_id = 1
        admin_user = User(admin_id, "admin", "admin@example.com", generate_password_hash("admin@123"))
        users_db[admin_id] = admin_user
        friends_db[admin_id] = []
        logging.info("Created admin user for testing")

# Initialize data when the app starts
try:
    initialize_data()
    logging.info("Application initialized successfully")
except Exception as e:
    logging.error(f"Error during initialization: {str(e)}")

# Routes
@app.route('/')
def index():
    # Get a sample of popular movies for the home page
    popular_movies = movies_df.sort_values('popularity', ascending=False).head(12)
    
    # Get latest releases
    latest_movies = movies_df.sort_values('release_date', ascending=False).head(12)
    
    # Get highest rated movies
    top_rated = movies_df.sort_values('vote_average', ascending=False).head(12)
    
    # Process release dates for template display
    movies_data = []
    for section in [popular_movies, latest_movies, top_rated]:
        section_data = []
        for _, movie in section.iterrows():
            movie_dict = movie.to_dict()
            # Convert Timestamp to year string if exists
            if pd.notna(movie['release_date']):
                movie_dict['release_year'] = str(movie['release_date'].year)
            else:
                movie_dict['release_year'] = 'N/A'
            section_data.append(movie_dict)
        movies_data.append(section_data)
    
    search_form = SearchForm()
    
    return render_template('index.html', 
                          popular_movies=movies_data[0],
                          latest_movies=movies_data[1],
                          top_rated=movies_data[2],
                          search_form=search_form)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    form = LoginForm()
    
    if form.validate_on_submit():
        username = form.username.data
        password = form.password.data
        
        # Find user by username
        user = None
        for u in users_db.values():
            if u.username == username:
                user = u
                break
        
        if user and check_password_hash(user.password_hash, password):
            login_user(user, remember=form.remember.data)
            flash('Login successful!', 'success')
            
            next_page = request.args.get('next')
            return redirect(next_page or url_for('index'))
        else:
            flash('Invalid username or password', 'danger')
    
    return render_template('login.html', form=form)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    form = RegistrationForm()
    
    if form.validate_on_submit():
        username = form.username.data
        email = form.email.data
        password = form.password.data
        
        # Check if username already exists
        username_exists = any(u.username == username for u in users_db.values())
        email_exists = any(u.email == email for u in users_db.values())
        
        if username_exists:
            flash('Username already exists. Please choose a different one.', 'danger')
        elif email_exists:
            flash('Email already exists. Please use a different one.', 'danger')
        else:
            # Create new user
            user_id = max(users_db.keys() or [0]) + 1
            password_hash = generate_password_hash(password)
            
            new_user = User(user_id, username, email, password_hash)
            users_db[user_id] = new_user
            friends_db[user_id] = []
            
            flash('Registration successful! You can now log in.', 'success')
            return redirect(url_for('login'))
    
    return render_template('register.html', form=form)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/search', methods=['GET', 'POST'])
def search():
    form = SearchForm()
    query = ''
    results = []
    
    if form.validate_on_submit() or request.args.get('query'):
        query = form.query.data or request.args.get('query', '')
        try:
            # Search for movies with titles containing the query
            results = movies_df[movies_df['title'].str.contains(query, case=False, na=False)]
            
            # If no results, try to search by genre
            if results.empty:
                # Extract genres list from the genres column
                genre_matches = []
                for _, row in movies_df.iterrows():
                    genres = row.get('genres', [])
                    if isinstance(genres, list):
                        genre_names = [g.get('name', '').lower() for g in genres if isinstance(g, dict)]
                        if any(query.lower() in genre.lower() for genre in genre_names):
                            genre_matches.append(row)
                
                if genre_matches:
                    results = pd.DataFrame(genre_matches)
                    flash(f"No movies found with title '{query}', showing movies in the '{query}' genre instead.", "info")
            
            # Process results to format dates
            if not results.empty:
                results_list = []
                for _, movie in results.iterrows():
                    movie_dict = movie.to_dict()
                    # Convert Timestamp to year string if exists
                    if pd.notna(movie_dict.get('release_date')):
                        movie_dict['release_year'] = str(movie_dict['release_date'].year)
                    else:
                        movie_dict['release_year'] = 'N/A'
                    results_list.append(movie_dict)
                return render_template('search.html', form=form, query=query, results=results_list)
                
        except Exception as e:
            logging.error(f"Search error: {str(e)}")
            flash("An error occurred while searching. Please try again.", "danger")
    
    return render_template('search.html', form=form, query=query, results=[])

@app.route('/movie/<int:movie_id>', methods=['GET', 'POST'])
def movie_details(movie_id):
    # Check if movie exists
    if movie_id not in movies_df['id'].values:
        flash("Movie not found", "danger")
        return redirect(url_for('index'))
    
    # Get movie details
    movie = movies_df[movies_df['id'] == movie_id].iloc[0]
    
    # Prepare movie data for display
    movie_dict = movie.to_dict()
    
    # Format the release date for display
    if pd.notna(movie_dict.get('release_date')):
        movie_dict['release_year'] = str(movie_dict['release_date'].year)
    else:
        movie_dict['release_year'] = 'N/A'
    
    # Get similar movies (content-based)
    similar_movie_ids = content_recommender.recommend(movie_id, n=6)
    
    # Get and process similar movies
    similar_movies_data = []
    for _, similar_movie in movies_df[movies_df['id'].isin(similar_movie_ids)].iterrows():
        similar_dict = similar_movie.to_dict()
        
        # Format release date for similar movies
        if pd.notna(similar_dict.get('release_date')):
            similar_dict['release_year'] = str(similar_dict['release_date'].year)
        else:
            similar_dict['release_year'] = 'N/A'
            
        similar_movies_data.append(similar_dict)
    
    # Get user's rating for this movie if logged in
    user_rating = None
    form = RatingForm()
    
    if current_user.is_authenticated:
        # Check if user has already rated this movie
        for rating in ratings_db:
            if rating.user_id == current_user.id and rating.movie_id == movie_id:
                user_rating = rating.rating
                form.rating.data = user_rating
                break
        
        # Handle rating submission
        if form.validate_on_submit():
            new_rating = form.rating.data
            
            # Update existing rating or create new one
            if user_rating:
                # Update existing rating
                for rating in ratings_db:
                    if rating.user_id == current_user.id and rating.movie_id == movie_id:
                        rating.rating = new_rating
                        break
            else:
                # Create new rating
                new_rating_obj = Rating(current_user.id, movie_id, new_rating)
                ratings_db.append(new_rating_obj)
                
                # Update the DataFrame for the recommenders
                new_rating_row = {'user_id': current_user.id, 'movie_id': movie_id, 'rating': new_rating}
                ratings_df = pd.concat([ratings_df, pd.DataFrame([new_rating_row])], ignore_index=True)
                
                # Update recommenders with new rating data
                collaborative_recommender.ratings_df = ratings_df
                collaborative_recommender._prepare_model()
                social_recommender.ratings_df = ratings_df
            
            flash('Your rating has been saved!', 'success')
            return redirect(url_for('movie_details', movie_id=movie_id))
    
    return render_template('movie_details.html', 
                          movie=movie_dict, 
                          similar_movies=similar_movies_data,
                          user_rating=user_rating,
                          form=form)

@app.route('/user/<int:user_id>')
def user_profile(user_id):
    # Check if user exists
    if user_id not in users_db:
        flash("User not found", "danger")
        return redirect(url_for('index'))
    
    # Get user data
    user = users_db[user_id]
    
    # Get user's ratings
    user_ratings = []
    for rating in ratings_db:
        if rating.user_id == user_id:
            movie = movies_df[movies_df['id'] == rating.movie_id].iloc[0]
            user_ratings.append({
                'movie_id': rating.movie_id,
                'movie_title': movie['title'],
                'rating': rating.rating
            })
    
    # Sort ratings by rating value (descending)
    user_ratings.sort(key=lambda x: x['rating'], reverse=True)
    
    # Get user's friends
    friends = []
    for friend_id in friends_db.get(user_id, []):
        if friend_id in users_db:
            friend = users_db[friend_id]
            friends.append({
                'user_id': friend_id,
                'username': friend.username
            })
    
    # Get friend recommendations if user is logged in and viewing own profile
    friend_recommendations = []
    if current_user.is_authenticated and current_user.id == user_id:
        friend_movie_ids = social_recommender.recommend(user_id, n=6)
        if friend_movie_ids:
            # Get movies recommended by friends
            friend_movies = movies_df[movies_df['id'].isin(friend_movie_ids)]
            
            # Process movies with formatted dates
            for _, movie in friend_movies.iterrows():
                movie_dict = movie.to_dict()
                # Format the release date
                if pd.notna(movie_dict.get('release_date')):
                    movie_dict['release_year'] = str(movie_dict['release_date'].year)
                else:
                    movie_dict['release_year'] = 'N/A'
                friend_recommendations.append(movie_dict)
    
    return render_template('user_profile.html', 
                          user=user,
                          ratings=user_ratings,
                          friends=friends,
                          friend_recommendations=friend_recommendations)

@app.route('/recommendations', methods=['GET', 'POST'])
@login_required
def recommendations():
    user_id = current_user.id
    movie_id = request.args.get('movie_id', type=int)
    recommendation_type = request.args.get('type', 'hybrid')
    
    recommended_movies = []
    
    # Process recommendations with properly formatted dates
    def process_movie_list(movie_list):
        processed_list = []
        for movie_dict in movie_list:
            # Convert Timestamp to year string if exists
            if pd.notna(movie_dict.get('release_date')):
                movie_dict['release_year'] = str(movie_dict['release_date'].year)
            else:
                movie_dict['release_year'] = 'N/A'
            processed_list.append(movie_dict)
        return processed_list
    
    # Generate recommendations based on type
    if recommendation_type == 'content' and movie_id:
        recommended_ids = content_recommender.recommend(movie_id, n=12)
        raw_movies = movies_df[movies_df['id'].isin(recommended_ids)].to_dict('records')
        recommended_movies = process_movie_list(raw_movies)
    elif recommendation_type == 'collaborative':
        if user_id in ratings_df['user_id'].values:
            recommended_ids = collaborative_recommender.recommend(user_id, n=12)
            raw_movies = movies_df[movies_df['id'].isin(recommended_ids)].to_dict('records')
            recommended_movies = process_movie_list(raw_movies)
        else:
            flash("No rating history found. Please rate some movies first.", "warning")
    elif recommendation_type == 'social':
        if user_id in users_df['user_id'].values:
            recommended_ids = social_recommender.recommend(user_id, n=12)
            if recommended_ids:
                raw_movies = movies_df[movies_df['id'].isin(recommended_ids)].to_dict('records')
                recommended_movies = process_movie_list(raw_movies)
            else:
                flash("No recommendations from friends. Your friends haven't rated any movies you haven't seen.", "info")
        else:
            flash("User profile data not found.", "danger")
    elif recommendation_type == 'hybrid':
        if user_id in users_df['user_id'].values:
            # Use the movie_id if provided, otherwise pass None
            recommended_ids = hybrid_recommender.recommend(user_id, movie_id if movie_id else None, n=12)
            raw_movies = movies_df[movies_df['id'].isin(recommended_ids)].to_dict('records')
            recommended_movies = process_movie_list(raw_movies)
        else:
            flash("User profile data not found.", "danger")
    
    # Get movie for content-based recommendations if provided
    movie = None
    if movie_id:
        movie_rows = movies_df[movies_df['id'] == movie_id]
        if not movie_rows.empty:
            movie_dict = movie_rows.iloc[0].to_dict()
            # Format the release date for this movie too
            if pd.notna(movie_dict.get('release_date')):
                movie_dict['release_year'] = str(movie_dict['release_date'].year)
            else:
                movie_dict['release_year'] = 'N/A'
            movie = movie_dict
    
    # Get popular movies for content recommendations
    popular_movies = None
    if recommendation_type == 'content' and not movie:
        popular_movies_df = movies_df.sort_values('popularity', ascending=False).head(6)
        popular_raw = popular_movies_df.to_dict('records')
        popular_movies = process_movie_list(popular_raw)
    
    return render_template('recommendation.html', 
                          recommended_movies=recommended_movies,
                          movie=movie,
                          popular_movies=popular_movies,
                          recommendation_type=recommendation_type)

@app.route('/add_friend/<int:friend_id>', methods=['POST'])
@login_required
def add_friend(friend_id):
    if friend_id not in users_db:
        flash("User not found", "danger")
        return redirect(url_for('index'))
    
    if friend_id == current_user.id:
        flash("You cannot add yourself as a friend", "warning")
        return redirect(url_for('user_profile', user_id=friend_id))
    
    if friend_id in friends_db.get(current_user.id, []):
        flash("This user is already your friend", "info")
    else:
        # Add to friends list
        if current_user.id not in friends_db:
            friends_db[current_user.id] = []
        
        friends_db[current_user.id].append(friend_id)
        
        # Update users_df for recommenders
        for idx, row in users_df.iterrows():
            if row['user_id'] == current_user.id:
                users_df.at[idx, 'friends'] = friends_db[current_user.id]
                break
        
        # Update the social recommender
        social_recommender.users_df = users_df
        
        flash(f"Added {users_db[friend_id].username} as a friend!", "success")
    
    return redirect(url_for('user_profile', user_id=friend_id))

# Error handlers
@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500
