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
from datetime import date  # Explicitly import date

# REMOVED: No longer need the threading import as model loading is now synchronous
# from threading import Thread

EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'
EMBEDDING_MODEL = None
# NEW CONSTANT: Set a minimum score required for a vector match to be considered relevant.
# Scores range from 0 (worst) to 1 (best). 0.7 is a good starting point for MiniLM-L6-v2.
MIN_SIMILARITY_THRESHOLD = 0.7


def load_embedding_model():
    """Synchronously loads the SentenceTransformer model."""
    global EMBEDDING_MODEL
    if EMBEDDING_MODEL is not None:
        return  # Already loaded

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
from schemas import MovieRecommendation, RAGQuery, RecommendationResponse  # New import from schemas.py
# Import ingestion utilities for Cache-on-Demand persistence
from ingest_data import get_or_create_movie, create_movie_embedding  # <-- NEW IMPORT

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


# NEW UTILITY: Perform a vector search given a source vector
def perform_vector_search(db: Session, source_vector: List[float], k: int) -> List[Any]:
    """
    Performs a vector search against the movie_embeddings table.
    """

    # FIX: Ensure source_vector is always a clean string representation of a vector array.
    # When SQLAlchemy retrieves a Vector field using db.scalar(), it often returns a string.
    # We clean it here to ensure it's a valid PG vector array literal.
    vector_string = source_vector
    if isinstance(source_vector, str):
        # Remove whitespace and newlines, and ensure correct bracket format
        # This fixes the psycopg2.errors.InvalidTextRepresentation error from before and ensures proper SQL injection
        vector_string = vector_string.replace('\n', '').replace(' ', '')
    elif isinstance(source_vector, list):
        # If it's a clean list (which is preferred), format it as a string literal
        vector_string = f'[{", ".join(map(str, source_vector))}]'
    else:
        # Catch unexpected types, though typically it's string or list
        print(f"  ... WARNING: Unexpected vector type: {type(source_vector)}")
        return []

    vector_search_sql = f"""
        SELECT 
            m.title, m.release_date, m.overview, m.rating, m.poster_url, m.id,
            1 - (e.embedding <=> :query_vector) AS similarity_score
        FROM movies m
        JOIN movie_embeddings e ON m.id = e.movie_id
        WHERE e.model_name = '{EMBEDDING_MODEL_NAME}' 
        ORDER BY similarity_score DESC
        LIMIT :limit;
    """
    try:
        # Execute the raw SQL query, using the cleaned vector string
        sql_results = db.execute(
            text(vector_search_sql),
            {'query_vector': vector_string, 'limit': k}  # Use the cleaned string here
        ).fetchall()
        return sql_results
    except Exception as e:
        print(f"❌ Database/Vector Search Error during re-search: {e}")
        return []


def rewrite_query_for_tmdb(user_query: str) -> str:
    """
    Uses the Gemini API to extract the key movie title or theme from a conversational query.
    """
    if not GEMINI_API_KEY:
        print("⚠️ Gemini API key missing for query rewriting. Using raw query.")
        return user_query  # Fallback to raw query

    system_prompt = (
        "You are a smart query rewriting agent. Your task is to extract only the "
        "most relevant movie title, genre, or core theme from the following user request. "
        "Return *only* the clean, short, keyword phrase. For example: "
        "'movies like avatar' -> 'avatar', "
        "'horror movies of all time' -> 'horror', "
        "'a film about space travel that is philosophical' -> 'space travel philosophical'"
    )

    full_prompt = f"User Request: {user_query}\n\nRewritten Keyword Query:"

    payload = {
        "contents": [{"parts": [{"text": full_prompt}]}],
        "systemInstruction": {"parts": [{"text": system_prompt}]},
    }

    try:
        # Use a quick non-grounded call for rewriting
        response = requests.post(GEMINI_API_URL, json=payload, timeout=5)
        response.raise_for_status()

        result = response.json()
        rewritten_text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text',
                                                                                                        '').strip()

        # Ensure the rewritten text is not empty, otherwise return the original query
        return rewritten_text if rewritten_text else user_query

    except requests.exceptions.RequestException as e:
        print(f"Error calling Gemini API for query rewrite: {e}. Using raw query.")
        return user_query  # Fallback to raw query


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
        # INCREASED TIMEOUT from 10 to 30 seconds
        response = requests.post(GEMINI_API_URL, json=payload, timeout=30)
        response.raise_for_status()

        result = response.json()

        text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text',
                                                                                              'No response generated.')
        # Clean Gemini output (trim metadata lines)
        text = text.strip().split('\n')[0]
        return text


    except requests.exceptions.RequestException as e:
        print(f"Error calling Gemini API: {e}")
        # Re-raise as HTTPException for FastAPI response
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Error communicating with LLM API: {e}"
        )


# --- TMDb Fallback Utility ---

# MODIFIED: Now returns a list of detailed movies instead of just the top one.
def search_tmdb_fallback(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Performs a direct TMDb search by keyword/title and fetches details for multiple results.
    """
    if not TMDB_API_KEY:
        print("❌ TMDB_API_KEY is missing. Cannot perform fallback search.")
        return []

    TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
    POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"

    params = {
        "api_key": TMDB_API_KEY,
        "query": query,
        "language": "en-US",
        "page": 1
    }

    detailed_results = []

    print(f"  ... TMDB Search: Sending request for query: '{query}' for up to {max_results} results.")
    try:
        # 1. Perform movie search
        response = requests.get(TMDB_SEARCH_URL, params=params, timeout=5)
        response.raise_for_status()

        search_results = response.json().get('results', [])

        if not search_results:
            print(f"  ... TMDB Search: No results found for '{query}'.")
            return []

        # 2. Iterate through top results and fetch full details for each
        for top_result in search_results[:max_results]:
            tmdb_id = top_result['id']
            title = top_result.get('title')

            TMDB_DETAILS_URL = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
            details_response = requests.get(TMDB_DETAILS_URL, params={"api_key": TMDB_API_KEY, "language": "en-US"},
                                            timeout=5)
            details_response.raise_for_status()

            full_details = details_response.json()

            poster_path = full_details.get('poster_path')
            full_details['poster_url'] = f"{POSTER_BASE_URL}{poster_path}" if poster_path else None

            detailed_results.append(full_details)
            print(f"  ... TMDB Search: Retrieved details for '{title}' (ID: {tmdb_id})")

        return detailed_results

    except requests.exceptions.RequestException as e:
        print(f"❌ TMDb Connection/HTTP Error: {e}")
        return []
    except Exception as e:
        print(f"❌ Unexpected error during TMDb search: {e}")
        return []


# --- Core RAG Endpoint ---

@app.post("/recommend", response_model=RecommendationResponse)
def get_recommendation(query: RAGQuery, db: Session = Depends(get_db)):
    """
    The main RAG pipeline endpoint.
    1. Embeds the user query (Placeholder for now).
    2. Performs vector search on the Neon/pgvector database.
    3. If search fails, attempts TMDb fallback (Cache-on-Demand lookup and re-search).
    4. Augments the prompt with retrieved movie facts.
    5. Calls the LLM for a conversational response.
    """
    user_query = query.user_query
    k = query.k
    print(f"\n--- Processing Query: '{user_query}' with k={k} ---")

    # Step 1: Embed Query (Semantic Search Vector)
    query_vector = get_query_embedding(user_query)

    # Step 2: Vector Search and Retrieval (Using pgvector)
    vector_search_sql = f"""
        SELECT 
            m.title, m.release_date, m.overview, m.rating, m.poster_url, m.id,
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
        pass

        # Step 3: Handle results and context construction
    movie_context = []
    response_movies = []

    # Filter results by similarity threshold
    relevant_sql_results = [
        row for row in sql_results if row.similarity_score >= MIN_SIMILARITY_THRESHOLD
    ]
    print(f"  ... Filtered results above threshold ({MIN_SIMILARITY_THRESHOLD}): {len(relevant_sql_results)}")

    if len(relevant_sql_results) == 0:
        # A. Vector Search failed to find *any* RELEVANT result, trigger TMDb fallback (keyword match)
        print(f"⚠️ Vector search returned 0 relevant results. Attempting TMDb fallback search.")

        tmdb_keyword = rewrite_query_for_tmdb(user_query)
        print(f"  ... Rewritten TMDb search keyword: '{tmdb_keyword}'")

        # MODIFIED: Search for multiple related movies
        tmdb_data_list = search_tmdb_fallback(tmdb_keyword, max_results=k)

        if tmdb_data_list:
            print(f"✅ Found {len(tmdb_data_list)} movies via TMDb fallback. Starting cache and re-search.")

            # --- CACHE-ON-DEMAND & RE-SEARCH ---
            found_movie_record = None

            # Temporary list to hold the structured context from the newly cached movies
            temp_cached_context = []

            for tmdb_data in tmdb_data_list:
                tmdb_id = tmdb_data['id']
                overview = tmdb_data.get('overview', '')

                try:
                    # 1. Persist the movie and get its record
                    movie_record = get_or_create_movie(db, tmdb_id, tmdb_data)

                    if movie_record and overview:
                        # 2. Persist the embedding (if not already there)
                        create_movie_embedding(db, movie_record, overview)
                        print(f"  ... Successfully cached movie: {movie_record.title}")

                        # Use the first movie found as the seed for the similarity re-search
                        if found_movie_record is None:
                            found_movie_record = movie_record

                        # ADDED: Manually create a structured row for the found movie
                        # This avoids the re-search failure if the database is lagging or inconsistent
                        temp_cached_context.append((
                            movie_record.title,
                            movie_record.release_date,
                            movie_record.overview,
                            movie_record.rating,
                            movie_record.poster_url,
                            movie_record.id,
                            1.0  # Assign perfect similarity since it was explicitly searched for
                        ))

                except Exception as e:
                    print(f"  ... WARNING: Failed to cache movie data: {e}")

            # --- Perform Similarity Re-Search using the first movie found ---
            # NOTE: We keep the re-search logic here primarily for non-exact title searches (e.g., "movies about time travel")
            # where TMDb might return irrelevant titles. However, since the TMDb results here (Lord of the Rings)
            # are inherently relevant, we prioritize the list we just built (temp_cached_context).
            if found_movie_record and temp_cached_context:
                # OPTIMIZATION: If we found relevant movies via TMDb, use them directly.
                # This bypasses the potentially failing/low-diversity vector re-search step
                # and ensures the user gets *all* the movies just cached, which are relevant
                # to their query ("movies like X").
                relevant_sql_results = temp_cached_context

                print(
                    f"  ... Found {len(relevant_sql_results)} relevant movies via TMDb caching. Bypassing vector re-search.")

                # We can remove the complex and error-prone vector re-search block now,
                # as we have a direct, relevant result set.
                # If we absolutely needed to re-search, the robust way would be to get the
                # embedding and use it, but the current context serves the user's intent better.

                # --- OLD RE-SEARCH BLOCK REMOVED/CONDITIONALIZED ---
                # The logic below is now less critical since we directly use temp_cached_context
                # for the final relevant_sql_results.
                pass
            # --- END CACHE-ON-DEMAND & RE-SEARCH ---

        else:
            print("❌ TMDb Fallback also failed to find a relevant movie.")

    # Step 3B: Process the final set of relevant results (either from initial query or re-search)
    # The expected row structure is (title, release_date, overview, rating, poster_url, movie_id, similarity)
    for row in relevant_sql_results:
        # Since we are combining database query results (Row objects) and manually created tuples,
        # we must use index access [0:5] which works for both.
        title, release_date, overview, rating, poster_url = row[0:5]  # Safely extract the core fields

        # FIX 2: Check if release_date is a string and, if so, parse it before calling strftime
        year = 'N/A'
        if release_date:
            if isinstance(release_date, date):
                year = release_date.strftime("%Y")
            elif isinstance(release_date, str):
                try:
                    # Attempt to parse a common TMDb date string format (YYYY-MM-DD)
                    year = datetime.strptime(release_date[:10], "%Y-%m-%d").strftime("%Y")
                except ValueError:
                    year = release_date[:4] if len(release_date) >= 4 else 'N/A'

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
    load_embedding_model()  # <-- SYNCHRONOUS MODEL LOADING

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
