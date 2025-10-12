import os
import time
import requests
import argparse
import functools
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from dotenv import load_dotenv
from typing import List, Optional
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from sqlalchemy import select

from sentence_transformers import SentenceTransformer
import tmdbsimple as tmdb
# Project Imports
from database import SessionLocal
from models import Movie, MovieEmbedding, MovieCacheLog, VECTOR_DIMENSION

# --- Configuration ---
load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
MOVIE_EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'  # The model used for vector generation

tmdb.API_KEY = TMDB_API_KEY

# FIX: Removed device='cpu' to prevent PyTorch meta tensor error.
# The model will now default to the available CPU, resolving the crash.
EMBEDDING_MODEL = SentenceTransformer(MOVIE_EMBEDDING_MODEL_NAME)

def retry(exceptions, tries=3, delay=2, backoff=2):
    def decorator_retry(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            _tries, _delay = tries, delay
            while _tries > 1:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    print(f"[RETRY] {func.__name__} failed with {e}. Retrying in {_delay}s...")
                    time.sleep(_delay)
                    _tries -= 1
                    _delay *= backoff
            return func(*args, **kwargs)
        return wrapper
    return decorator_retry

def get_or_create_movie(db: Session, tmdb_id: int, movie_data: dict) -> Optional[Movie]:
    """
    Checks if a movie exists by tmdb_id, or creates it if it doesn't.
    If the movie exists, its last_accessed time is updated.
    """
    # 1. Check for existing movie
    movie = db.scalar(select(Movie).filter(Movie.tmdb_id == tmdb_id))

    if movie:
        print(f"   [DB] Found existing movie: {movie.title}. Updating access time.")
        # SQLAlchemy's onupdate will handle last_accessed update on commit
        return movie

    # 2. Create new movie entry
    print(f"   [DB] Creating new movie entry for TMDB ID: {tmdb_id}")
    try:
        new_movie = Movie(
            tmdb_id=tmdb_id,
            title=movie_data.get('title'),
            overview=movie_data.get('overview'),
            genres=", ".join([g['name'] for g in movie_data.get('genres', [])]),
            release_date=datetime.strptime(movie_data.get('release_date', '1900-01-01'),
                                           '%Y-%m-%d').date() if movie_data.get('release_date') else None,
            poster_url=f"https://image.tmdb.org/t/p/w500{movie_data.get('poster_path')}" if movie_data.get(
                'poster_path') else None,
            rating=movie_data.get('vote_average'),
            popularity=movie_data.get('popularity')
        )
        db.add(new_movie)
        db.commit()
        db.refresh(new_movie)
        return new_movie
    except Exception as e:
        db.rollback()
        print(f"   [DB ERROR] Failed to create movie with TMDB ID {tmdb_id}: {e}")
        return None



def create_movie_embedding(db: Session, movie: Movie, overview: str):
    """
    Generates an embedding for the movie's overview and saves it.
    """
    if not EMBEDDING_MODEL:
        print("   [EMBEDDING] Skipping embedding: model not loaded.")
        return

    # 1. Check if embedding already exists for this model
    existing_embedding = db.scalar(
        select(MovieEmbedding).filter(
            MovieEmbedding.movie_id == movie.id,
            MovieEmbedding.model_name == MOVIE_EMBEDDING_MODEL_NAME
        )
    )

    if existing_embedding:
        print(f"   [EMBEDDING] Embedding already exists for movie ID {movie.id}.")
        return

    # 2. Generate the vector
    print(f"   [EMBEDDING] Generating vector for '{movie.title}'...")
    try:
        # Generate embedding (returns a numpy array)
        vector = EMBEDDING_MODEL.encode(overview)

        # 3. Create the embedding record
        new_embedding = MovieEmbedding(
            movie_id=movie.id,
            embedding=vector,
            model_name=MOVIE_EMBEDDING_MODEL_NAME
        )
        db.add(new_embedding)
        db.commit()
        print(f"   [EMBEDDING] Successfully stored embedding for '{movie.title}'.")
    except Exception as e:
        db.rollback()
        print(f"   [EMBEDDING ERROR] Failed to create embedding for '{movie.title}': {e}")


def log_cache_status(db: Session, tmdb_id: int, endpoint: str, status: str, response_time_ms: float):
    """Logs the TMDb fetch operation."""
    log_entry = MovieCacheLog(
        tmdb_id=tmdb_id,
        endpoint=endpoint,
        cache_status=status,
        response_time_ms=response_time_ms
    )
    db.add(log_entry)
    try:
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"   [LOG ERROR] Failed to log cache status: {e}")


# --- TMDb Fetching ---

def fetch_popular_movies(db: Session, pages: int = 2):
    """
    Fetches popular movies and processes them for ingestion.
    """
    if not tmdb or not TMDB_API_KEY:
        return

    # FIX: Initialize tmdb.Discover() for the discovery endpoint.
    # tmdb.Movies() does not accept 'sort_by'.
    popular = tmdb.Discover()

    print(f"\n--- Starting TMDb Fetch (Popular Movies, {pages} Pages) ---")
    start_time_total = time.time()

    for page in range(1, pages + 1):
        print(f"\n🎬 Processing Page {page}...")

        start_time_fetch = time.time()
        try:
            # FIX: Use the .movie() method on the Discover object and include the sort_by parameter.
            response = popular.movie(sort_by='popularity.desc', page=page)
            elapsed_time_fetch = (time.time() - start_time_fetch) * 1000  # ms
        except Exception as e:
            print(f"❌ TMDb API request failed for page {page}: {e}")
            time.sleep(1)  # Be gentle with the API
            continue

        for item in response.get('results', []):
            tmdb_id = item['id']
            title = item.get('title', 'N/A')

            # Use 'details' to get the full metadata including genres
            start_time_detail = time.time()
            try:
                # This simulates fetching full details for cache-on-demand
                movie_details = tmdb.Movies(tmdb_id).info()
                elapsed_time_detail = (time.time() - start_time_detail) * 1000

                # 1. Log the API fetch
                log_cache_status(db, tmdb_id, '/discover/movie', 'fetched', elapsed_time_fetch + elapsed_time_detail)

                # 2. Get or create the movie metadata
                movie_record = get_or_create_movie(db, tmdb_id, movie_details)

                # 3. Embed and save the vector
                if movie_record and movie_details.get('overview'):
                    create_movie_embedding(db, movie_record, movie_details['overview'])

            except Exception as e:
                db.rollback()
                print(f"   [INGESTION ERROR] Failed to process movie '{title}' (ID {tmdb_id}): {e}")

            # Respect API limits (TMDb is typically 40 requests every 10 seconds)
            time.sleep(0.05)

    total_time = time.time() - start_time_total
    print(f"\n--- Ingestion Complete in {total_time:.2f} seconds ---")


# --- Main Execution ---

if __name__ == "__main__":
    if not EMBEDDING_MODEL:
        print("Cannot run ingestion without a loaded SentenceTransformer model. Please fix installation.")
    elif not TMDB_API_KEY:
        print("Cannot run ingestion without TMDB_API_KEY set in your environment.")
    else:
        db = SessionLocal()
        # You can adjust 'pages' to ingest more data (each page is ~20 movies)
        fetch_popular_movies(db, pages=5)
        db.close()
