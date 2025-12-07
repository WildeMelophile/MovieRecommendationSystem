import os
import logging
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session, flash
from data_processor import load_and_preprocess_data, generate_sample_ratings, generate_sample_users
from recommender import ContentBasedRecommender, CollaborativeRecommender, SocialRecommender, HybridRecommender

# Configure logging
logging.basicConfig(level=logging.DEBUG)

# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "movie_recommendation_secret")

# Global variables for data and recommenders
movies_df = None
credits_df = None
ratings_df = None
users_df = None
content_recommender = None
collaborative_recommender = None
social_recommender = None
hybrid_recommender = None

def initialize_data():
    global movies_df, credits_df, ratings_df, users_df
    global content_recommender, collaborative_recommender, social_recommender, hybrid_recommender
    
    # Load and preprocess data
    movies_df, credits_df = load_and_preprocess_data()
    
    # Generate sample ratings and users data
    ratings_df = generate_sample_ratings(movies_df)
    users_df = generate_sample_users(ratings_df)
    
    # Initialize recommenders
    content_recommender = ContentBasedRecommender(movies_df, credits_df)
    collaborative_recommender = CollaborativeRecommender(ratings_df)
    social_recommender = SocialRecommender(ratings_df, users_df)
    hybrid_recommender = HybridRecommender(
        content_recommender, 
        collaborative_recommender, 
        social_recommender
    )
    
    logging.info("Data and recommenders initialized successfully!")

# Initialize data when the app starts
initialize_data()

@app.route('/')
def index():
    # Get a sample of popular movies for the home page
    popular_movies = movies_df.sort_values('popularity', ascending=False).head(10)
    return render_template('index.html', movies=popular_movies.to_dict('records'))

@app.route('/search', methods=['GET', 'POST'])
def search():
    query = request.args.get('query', '')
    if query:
        try:
            # Search for movies with titles containing the query
            results = movies_df[movies_df['title'].str.contains(query, case=False, na=False)]
            
            # If no results, try to search by genre
            if results.empty:
                # Try to find genre matches
                genre_matches = movies_df[movies_df['genres_list'].apply(
                    lambda x: any(query.lower() in genre.lower() for genre in x if isinstance(x, list))
                )]
                
                if not genre_matches.empty:
                    results = genre_matches
                    flash(f"No movies found with title '{query}', showing movies in the '{query}' genre instead.", "info")
                
            return render_template('search.html', query=query, results=results.to_dict('records'))
        except Exception as e:
            logging.error(f"Search error: {str(e)}")
            flash("An error occurred while searching. Please try again.", "danger")
            return render_template('search.html', query=query, results=[])
            
    return render_template('search.html', query='', results=[])

@app.route('/movie/<int:movie_id>')
def movie_details(movie_id):
    # Check if movie exists
    if movie_id not in movies_df['id'].values:
        flash("Movie not found", "danger")
        return redirect(url_for('index'))
    
    # Get movie details
    movie = movies_df[movies_df['id'] == movie_id].iloc[0]
    return render_template('movie_details.html', movie=movie.to_dict())

@app.route('/user/<int:user_id>')
def user_profile(user_id):
    # Check if user exists
    if user_id not in users_df['user_id'].values:
        flash("User not found", "danger")
        return redirect(url_for('index'))
    
    # Get user data
    user = users_df[users_df['user_id'] == user_id].iloc[0]
    
    # Get user's ratings
    user_ratings = ratings_df[ratings_df['user_id'] == user_id].sort_values('rating', ascending=False)
    
    # Get user's friends
    friends = []
    for friend_id in user['friends']:
        if friend_id in users_df['user_id'].values:
            friend = users_df[users_df['user_id'] == friend_id].iloc[0]
            friends.append({
                'user_id': friend_id,
                'username': friend['username']
            })
    
    return render_template('user_profile.html', 
                          user=user.to_dict(), 
                          ratings=user_ratings.to_dict('records'),
                          friends=friends)

@app.route('/recommendations', methods=['GET', 'POST'])
def recommendations():
    if request.method == 'POST':
        # Safely convert form values to integers with proper validation
        try:
            user_id = int(request.form.get('user_id', '') or 0)
        except ValueError:
            user_id = 0
            
        try:
            movie_id = int(request.form.get('movie_id', '') or 0)
        except ValueError:
            movie_id = 0
            
        recommendation_type = request.form.get('recommendation_type', 'hybrid')
        
        # Store in session for persistence
        session['user_id'] = user_id
        session['movie_id'] = movie_id
        session['recommendation_type'] = recommendation_type
    else:
        # Get from session or use defaults
        user_id = session.get('user_id', 0)
        movie_id = session.get('movie_id', 0)
        recommendation_type = session.get('recommendation_type', 'hybrid')
    
    recommended_movies = []
    
    # Generate recommendations based on type
    if recommendation_type == 'content' and movie_id:
        recommended_ids = content_recommender.recommend(movie_id, n=10)
        recommended_movies = movies_df[movies_df['id'].isin(recommended_ids)].to_dict('records')
    elif recommendation_type == 'collaborative' and user_id:
        if user_id in ratings_df['user_id'].values:
            recommended_ids = collaborative_recommender.recommend(user_id, n=10)
            recommended_movies = movies_df[movies_df['id'].isin(recommended_ids)].to_dict('records')
        else:
            flash("No rating history for this user.", "warning")
    elif recommendation_type == 'social' and user_id:
        if user_id in users_df['user_id'].values:
            recommended_ids = social_recommender.recommend(user_id, n=10)
            recommended_movies = movies_df[movies_df['id'].isin(recommended_ids)].to_dict('records')
        else:
            flash("User not found.", "danger")
    elif recommendation_type == 'hybrid' and user_id:
        if user_id in users_df['user_id'].values:
            # Use the movie_id if provided, otherwise pass None
            recommended_ids = hybrid_recommender.recommend(user_id, movie_id if movie_id else None, n=10)
            recommended_movies = movies_df[movies_df['id'].isin(recommended_ids)].to_dict('records')
        else:
            flash("User not found.", "danger")
    
    # Get all user IDs and movie titles for the form
    all_users = users_df['user_id'].tolist()
    all_movies = movies_df[['id', 'title']].values.tolist()
    
    return render_template('recommendation.html', 
                          recommended_movies=recommended_movies,
                          all_users=all_users,
                          all_movies=all_movies,
                          user_id=user_id,
                          movie_id=movie_id,
                          recommendation_type=recommendation_type)

# Error handlers
@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

if __name__ == "__main__":
    app.run(debug=True)
