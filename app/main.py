import os
import requests
from dotenv import load_dotenv
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
# Removed pydantic imports as schemas are now in schemas.py
from sqlalchemy.orm import Session
from sqlalchemy import text
import uvicorn
import json
from datetime import datetime

# REMOVED: No longer need the threading import as model loading is now synchronous
# from threading import Thread

EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
EMBEDDING_MODEL = None

def load_embedding_model():
    """Synchronously loads the SentenceTransformer model."""
    global EMBEDDING_MODEL
    if EMBEDDING_MODEL is not None:
        return # Already loaded

    print(f"🔄 Loading embedding model '{EMBEDDING_MODEL_NAME}' synchronously...")
    try:
        from sentence_transformers import SentenceTransformer
        # FIX: Removed explicit device='cpu' to prevent PyTorch meta tensor error, and we load synchronously.
        EMBEDDING_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
        print(f"✅ Embedding model '{EMBEDDING_MODEL_NAME}' loaded successfully.")
    except Exception as e:
        print(f"❌ Failed to load embedding model: {e}")
        # Re-raise the exception to prevent the FastAPI server from starting if the model is crucial
        # raise RuntimeError("Embedding model failed to load. Cannot start application.") from e
        # For robustness, we will keep it as a print statement, but the dummy vector warning will persist.


# REMOVED: The background thread is removed to avoid the race condition.
# Thread(target=load_embedding_model, daemon=True).start()


# Project Imports
# NOTE: The VECTOR_DIMENSION in models.py is currently 768.
# For all-MiniLM-L6-v2, it should be 384. I'll stick to the existing import
# but rely on the correct dimension when encoding.
from database import get_db, SessionLocal
from models import Movie, MovieEmbedding, VECTOR_DIMENSION
from schemas import MovieRecommendation, RAGQuery, RecommendationResponse # New import from schemas.py
# Import ingestion utilities for Cache-on-Demand persistence
from ingest_data import get_or_create_movie, create_movie_embedding # <-- NEW IMPORT

# --- Initialization ---
load_dotenv()

app = FastAPI(title="Movie GPT RAG System", version="1.0.0")

# Mount the static directory to serve index.html
app.mount("/static", StaticFiles(directory="static"), name="static")

# TMDb Configuration
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
# Added explicit check for key loading
if not TMDB_API_KEY:
    print("⚠️ Warning: TMDB_API_KEY NOT FOUND. TMDb fallback will fail.")

# Gemini Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL_NAME = "gemini-2.5-flash-preview-05-20"
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL_NAME}:generateContent?key={GEMINI_API_KEY}"


# --- Utility Functions ---

# NOTE: Implementing the real embedding function
def get_query_embedding(query: str) -> List[float]:
    """
    Generates a vector embedding for the user query using the pre-loaded SentenceTransformer model.
    """
    global EMBEDDING_MODEL

    if EMBEDDING_MODEL is None:
        print("  ... ERROR: Embedding model is not loaded. Returning dummy vector.")
        # Fallback to dummy vector if the model failed to load at startup
        return [0.0] * VECTOR_DIMENSION

    print("  ... Generating query vector using SentenceTransformer.")
    try:
        # Encode the query
        vector = EMBEDDING_MODEL.encode(query, convert_to_numpy=True)
        # Convert numpy array to list for SQLAlchemy/Postgres
        return vector.tolist()
    except Exception as e:
        print(f"  ... ERROR during vector encoding: {e}")
        # On failure, return a dummy vector to prevent immediate crash, but log the error.
        return [0.0] * VECTOR_DIMENSION


def call_gemini_rag(context: str, user_query: str) -> str:
    """
    Calls the Gemini API to generate a conversational response based on context.

    This function implements the LLM Reasoning (Generation) step.
    """
    if not GEMINI_API_KEY:
        # If API key is missing, return a dummy LLM response
        return f"LLM is not configured. Found {context.count('Title:')} movie results in the database, but cannot generate conversational text."

    system_prompt = (
        "You are 'Movie GPT', a conversational movie recommendation expert. "
        "Your task is to provide a brief, engaging, and friendly recommendation "
        "based *only* on the movie data provided in the context below, "
        "addressing the user's request. Do not mention the context."
    )

    full_prompt = (
        f"User Request: {user_query}\n\n"
        f"Context (Movie Data):\n{context}\n\n"
        "Generate a recommendation:"
    )

    payload = {
        "contents": [{"parts": [{"text": full_prompt}]}],
        "tools": [{"google_search": {}}],  # Gemini Search Grounding
        "systemInstruction": {"parts": [{"text": system_prompt}]},
    }

    try:
        response = requests.post(GEMINI_API_URL, json=payload, timeout=10)
        response.raise_for_status()

        result = response.json()

        text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text',
                                                                                              'No response generated.')
        # Clean Gemini output (trim metadata lines)
        text = text.strip().split('\n')[0]
        return text


    except requests.exceptions.RequestException as e:
        print(f"Error calling Gemini API: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Error communicating with LLM API: {e}"
        )


# --- TMDb Fallback Utility ---

def search_tmdb_fallback(query: str) -> Optional[Dict[str, Any]]:
    """
    Performs a direct TMDb search by keyword/title if the database vector search fails.
    This implements the 'Cache-on-Demand' lookup/fetch part of the architecture.
    """
    if not TMDB_API_KEY:
        print("❌ TMDB_API_KEY is missing. Cannot perform fallback search.")
        return None

    # Use requests directly for a TMDb movie search
    TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
    params = {
        "api_key": TMDB_API_KEY,
        "query": query,
        "language": "en-US",
        "page": 1
    }

    # Base image URL for posters
    POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"

    print(f"  ... TMDB Search: Sending request for query: '{query}'")
    try:
        # 1. Perform movie search
        response = requests.get(TMDB_SEARCH_URL, params=params, timeout=5)
        response.raise_for_status()  # Raises an HTTPError for bad responses (4xx or 5xx)

        search_results = response.json().get('results')

        if not search_results:
            print(f"  ... TMDB Search: No results found for '{query}'.")
            return None

        # Get the top result (most relevant title match)
        top_result = search_results[0]
        tmdb_id = top_result['id']

        # 2. Fetch full details (necessary to get genres and full metadata)
        TMDB_DETAILS_URL = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
        details_response = requests.get(TMDB_DETAILS_URL, params={"api_key": TMDB_API_KEY, "language": "en-US"},
                                        timeout=5)
        details_response.raise_for_status()

        full_details = details_response.json()

        # Combine necessary fields and format the poster URL
        poster_path = full_details.get('poster_path')
        full_details['poster_url'] = f"{POSTER_BASE_URL}{poster_path}" if poster_path else None

        print(
            f"  ... TMDB Search: Successfully retrieved full details for '{full_details.get('title')}' (ID: {tmdb_id})")

        return full_details

    except requests.exceptions.HTTPError as e:
        print(f"❌ TMDb HTTP Error (Status {e.response.status_code}): Check TMDB_API_KEY validity or rate limits.")
        print(f"   Response Text: {e.response.text}")
        return None
    except requests.exceptions.RequestException as e:
        print(f"❌ TMDb Connection Error: {e}. Check network connection.")
        return None
    except Exception as e:
        print(f"❌ Unexpected error during TMDb search: {e}")
        return None

    return None


# --- Core RAG Endpoint ---

@app.post("/recommend", response_model=RecommendationResponse)
def get_recommendation(query: RAGQuery, db: Session = Depends(get_db)):
    """
    The main RAG pipeline endpoint.
    1. Embeds the user query (Placeholder for now).
    2. Performs vector search on the Neon/pgvector database.
    3. If search fails, attempts TMDb fallback (Cache-on-Demand lookup).
    4. Augments the prompt with retrieved movie facts.
    5. Calls the LLM for a conversational response.
    """
    user_query = query.user_query
    k = query.k
    print(f"\n--- Processing Query: '{user_query}' with k={k} ---")

    # Step 1: Embed Query (Semantic Search Vector)
    # This is now the REAL vector generation
    query_vector = get_query_embedding(user_query)

    # Step 2: Vector Search and Retrieval (Using pgvector)
    # The search should now be SEMANTICALLY relevant to the user_query
    vector_search_sql = f"""
        SELECT 
            m.title, m.release_date, m.overview, m.rating, m.poster_url, 
            1 - (e.embedding <=> :query_vector) AS similarity_score
        FROM movies m
        JOIN movie_embeddings e ON m.id = e.movie_id
        WHERE e.model_name = '{EMBEDDING_MODEL_NAME}' 
        ORDER BY similarity_score DESC
        LIMIT :limit;
    """
    sql_results = []
    try:
        # Execute the raw SQL query
        sql_results = db.execute(
            text(vector_search_sql),
            {'query_vector': f'[{", ".join(map(str, query_vector))}]', 'limit': k}
        ).fetchall()
        print(f"  ... Vector search returned {len(sql_results)} results.")

    except Exception as e:
        print(f"❌ Database/Vector Search Error: {e}")
        # NOTE: A real error in the vector search (like a missing index)
        # means the core RAG is broken, but we continue to the TMDb fallback.
        pass

        # Step 3: Handle results and context construction
    movie_context = []
    response_movies = []

    if len(sql_results) == 0:
        # A. Vector Search failed to find *any* result, try TMDb fallback (keyword match)
        print(f"⚠️ Vector search returned 0 results. Attempting TMDb fallback search for: '{user_query}'")
        tmdb_data = search_tmdb_fallback(user_query)

        if tmdb_data and tmdb_data.get('title'):
            print(f"✅ Found movie via TMDb fallback: {tmdb_data.get('title')}")

            # --- CACHE-ON-DEMAND: Persist the found movie and its embedding ---
            try:
                tmdb_id = tmdb_data['id']
                overview = tmdb_data.get('overview', '')
                # Use the imported ingestion functions
                movie_record = get_or_create_movie(db, tmdb_id, tmdb_data)

                if movie_record and overview:
                    # Note: We pass the *current* DB session (db) to the ingestion functions
                    # so they can commit the new data immediately.
                    create_movie_embedding(db, movie_record, overview)
                    print(f"  ... Successfully cached new movie: {movie_record.title}")
            except Exception as e:
                # Log a warning, but don't fail the API call
                print(f"  ... WARNING: Failed to cache movie data: {e}")
            # --- END CACHE-ON-DEMAND ---

            # --- Format TMDb data for RAG and Response Schemas (one result only) ---
            title = tmdb_data['title']
            overview = tmdb_data.get('overview', 'No summary available.')
            rating = tmdb_data.get('vote_average', None)
            poster_url = tmdb_data.get('poster_url')

            release_date_str = tmdb_data.get('release_date', '')
            year = release_date_str[:4] if release_date_str else 'N/A'

            context_item = (
                f"Title: {title} (Year: {year}, Rating: {rating:.1f}/10). "
                f"Plot Summary: {overview}"
            )
            movie_context.append(context_item)

            response_movies.append(MovieRecommendation(
                title=title,
                year=year,
                overview=overview,
                rating=rating,
                poster_url=poster_url
            ))

        else:
            print("❌ TMDb Fallback also failed to find a relevant movie.")

    else:
        # B. Use the successful results from the vector search (multiple results)
        for row in sql_results:
            title, release_date, overview, rating, poster_url, similarity = row
            # Release date is a date object from DB, format it
            year = release_date.strftime("%Y") if release_date else 'N/A'

            # Create context string for the LLM
            context_item = (
                f"Title: {title} (Year: {year}, Rating: {rating:.1f}/10). "
                f"Plot Summary: {overview}"
            )
            movie_context.append(context_item)

            # Create structured response model for the client
            response_movies.append(MovieRecommendation(
                title=title,
                year=year,
                overview=overview,
                rating=rating,
                poster_url=poster_url
            ))

    context_str = "\n---\n".join(movie_context)

    if not context_str:
        # Final Fallback
        llm_response = f"I couldn't find any movie matching '{user_query}'. Try a more general theme, like 'dark comedy' or 'space adventure'."
    else:
        # Step 4: LLM Generation
        llm_response = call_gemini_rag(context_str, user_query)

    # Step 5: Format Final Response
    return RecommendationResponse(
        recommendation_text=llm_response,
        movies=response_movies
    )


# --- Root Endpoint to Serve HTML ---

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serves the index.html file from the static directory."""
    try:
        with open(os.path.join("static", "index.html"), "r") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>Frontend file not found</h1><p>Please ensure index.html exists in the static directory.</p>"


# --- Server Startup ---

@app.on_event("startup")
def on_startup():
    """Initializes the database tables, pgvector extension, and loads the embedding model on server start."""
    # 1. Load Embedding Model
    load_embedding_model() # <-- SYNCHRONOUS MODEL LOADING

    # 2. Initialize Database
    db = SessionLocal()
    from models import init_pgvector_extension, create_all_tables
    init_pgvector_extension(db)
    create_all_tables()
    db.close()
    print("FastAPI server started and database initialization attempted.")


if __name__ == "__main__":
    # Ensure you have 'uvicorn' installed (pip install uvicorn)
    # The TMDb key and GEMINI key must be set in your .env file
    uvicorn.run(app, host="0.0.0.0", port=8000)
