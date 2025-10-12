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
        # For robustness, we will keep it as a print statement, but the dummy vector warning will persist.
        return [0.0] * VECTOR_DIMENSION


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

# Dictionary to map common keywords to TMDb genre IDs (partial list for demonstration)
# This mapping is crucial for intelligent searching!
TMDB_GENRE_MAP = {
    'action': 28, 'adventure': 12, 'animation': 16, 'comedy': 35, 'crime': 80,
    'documentary': 99, 'drama': 18, 'family': 10751, 'fantasy': 14, 'history': 36,
    'horror': 27, 'music': 10402, 'mystery': 9648, 'romance': 10749, 'sci-fi': 878,
    'tv movie': 10770, 'thriller': 53, 'war': 10752, 'western': 37, 'hollywood': 0
    # Use 0 or special logic for broad terms
}

# NEW CONSTANT: Keywords that suggest a need for Google Search over TMDb
GOOGLE_PRIORITY_KEYWORDS = ['indian', 'bollywood', 'tollywood', 'korean', 'chinese', 'japanese', 'feel good',
                            'best rated']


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


# NEW UTILITY: Function to use Google Search grounding for unknown movie queries
def call_gemini_search_fallback(user_query: str) -> Dict[str, Any]:
    """
    Calls Gemini API with Google Search grounding to find information about a movie that could not be found via DB or TMDb.
    This now uses a two-step LLM process: Search (raw text) -> Format (structured JSON).
    """
    print("  ... Gemini Search Fallback: Starting two-step search (Grounded Text -> Structured JSON).")
    if not GEMINI_API_KEY:
        return {
            "recommendation_text": "The movie could not be found via database, TMDb, or Google Search fallback (API key is missing).",
            "movies": []
        }

    # --- STEP 1: Grounded Search (Raw Text Output) ---
    search_prompt = (
        "You are a web search expert. The user is asking for a list of movies. "
        "Use the Google Search grounding tool to find the top 5 relevant movies. "
        "List the title, release year, a short plot summary, an average rating, and a direct URL to a poster image for each found movie. "
        "Format the output as a clean, easy-to-read text list, one movie per line, including all details."
    )
    full_search_prompt = f"Find and list the details for the top 5 movies related to this query: {user_query}"

    search_payload = {
        "contents": [{"parts": [{"text": full_search_prompt}]}],
        "tools": [{"google_search": {}}],  # Google Search tool is ON
        "systemInstruction": {"parts": [{"text": search_prompt}]},
    }

    raw_search_text = ""
    try:
        # EXTENDED TIMEOUT TO 60 SECONDS
        search_response = requests.post(GEMINI_API_URL, json=search_payload, timeout=60)
        search_response.raise_for_status()
        search_result = search_response.json()
        raw_search_text = search_result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text',
                                                                                                                '').strip()
        print(f"  ... Step 1 (Search) succeeded. Raw text length: {len(raw_search_text)}")
    except requests.exceptions.RequestException as e:
        print(f"❌ Step 1 (Search) failed: {e}")
        return {
            "recommendation_text": f"I'm sorry, I couldn't access external search to find that movie right now. Error: {e}",
            "movies": []
        }

    if not raw_search_text:
        return {
            "recommendation_text": f"I ran a web search for '{user_query}', but no movies were found.",
            "movies": []
        }

    # --- STEP 2: Structured Formatting (JSON Output) ---
    print("  ... Step 2: Formatting raw text into structured JSON.")

    response_schema = {
        "type": "OBJECT",
        "properties": {
            "recommendation_text": {"type": "STRING",
                                    "description": "A brief, conversational introduction summarizing the following recommendations."},
            "movies": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "title": {"type": "STRING"},
                        "year": {"type": "STRING", "description": "The release year (e.g., '2023')."},
                        "overview": {"type": "STRING", "description": "A very short, one-sentence plot summary."},
                        "rating": {"type": "STRING", "description": "The average rating (e.g., '8.2' or 'N/A')."},
                        "poster_url": {"type": "STRING",
                                       "description": "The direct URL of the movie's image or poster."}
                    },
                    "required": ["title", "year", "overview", "rating", "poster_url"]
                }
            }
        },
        "required": ["recommendation_text", "movies"]
    }

    formatting_prompt = (
        "Take the raw movie data provided below and restructure it into the exact JSON format requested in the schema. "
        "Ensure the 'recommendation_text' provides a brief, conversational summary of the movies listed. "
        "Raw Movie Data:\n---\n"
        f"{raw_search_text}"
        "\n---"
    )

    formatting_payload = {
        "contents": [{"parts": [{"text": formatting_prompt}]}],
        # Google Search tool is OFF here
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": response_schema
        }
    }

    try:
        formatting_response = requests.post(GEMINI_API_URL, json=formatting_payload, timeout=30)
        formatting_response.raise_for_status()

        format_result = formatting_response.json()
        json_text = format_result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', '{}')

        # Parse the structured JSON response
        parsed_json = json.loads(json_text)
        return parsed_json

    except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
        print(f"❌ Step 2 (Formatting/JSON Decode) failed: {e}")
        return {
            "recommendation_text": "I found the movie data, but failed to format it correctly for the cards. Please try again.",
            "movies": []
        }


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
        "tools": [{"google_search": {}}],  # Gemini Search Grounding for general knowledge/safety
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

def search_tmdb_fallback(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Performs a smart TMDb fallback search using Discovery API based on keywords.
    Prioritizes popularity and high ratings for genre/theme searches.
    """
    if not TMDB_API_KEY:
        print("❌ TMDB_API_KEY is missing. Cannot perform fallback search.")
        return []

    # New strategy: Use TMDb Discover endpoint for intelligent, genre-based searching
    TMDB_DISCOVER_URL = "https://api.themoviedb.org/3/discover/movie"
    POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"

    # 1. Attempt to map the query keyword to a TMDb Genre ID
    genre_name = query.lower().split()[0]  # Simplistically takes the first word as a genre guess
    genre_id = TMDB_GENRE_MAP.get(genre_name, None)

    params = {
        "api_key": TMDB_API_KEY,
        "language": "en-US",
        "page": 1,
        # Sort by best rating, but ensure it has enough votes (vote_count.desc)
        "sort_by": "vote_average.desc",
        "vote_count.gte": 100,  # Only consider movies with at least 100 votes for quality
        "include_adult": False,
        "primary_release_date.lte": datetime.now().strftime('%Y-%m-%d')
    }

    # 2. Add genre filter if a matching genre ID was found
    if genre_id and genre_id != 0:
        params['with_genres'] = genre_id
        print(f"  ... TMDB Search: Using Discover API for Genre ID: {genre_id} (Keyword: '{genre_name}')")
    else:
        # If it's not a clear genre (like 'lord of rings' or 'hollywood'), fall back to general title search
        # This uses the less intelligent search endpoint, but is necessary for specific titles.
        TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
        params.pop("sort_by", None)  # Remove sorting for the search endpoint
        params.pop("vote_count.gte", None)
        params['query'] = query

        print(f"  ... TMDB Search: Using standard Search API for Keyword: '{query}'")

        try:
            # 1. Perform movie search
            response = requests.get(TMDB_SEARCH_URL, params=params, timeout=5)
            response.raise_for_status()
            search_results = response.json().get('results', [])

            if not search_results:
                print(f"  ... TMDB Search: No results found for '{query}'.")
                return []

            # Use the search results directly (no Discover API call needed)
            detailed_results = []
            for top_result in search_results[:max_results]:
                tmdb_id = top_result['id']
                title = top_result.get('title')

                # Need full details to get genres/overview for good context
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

    # --- Discovery API execution (only if genre was found) ---
    print(f"  ... TMDB Search: Sending Discovery request for up to {max_results} results.")
    try:
        response = requests.get(TMDB_DISCOVER_URL, params=params, timeout=5)
        response.raise_for_status()
        search_results = response.json().get('results', [])

        if not search_results:
            print(f"  ... TMDB Search: No popular results found for the detected genre: '{genre_name}'.")
            return []

        # Process the top popular results (no need for a second details fetch as Discover often has enough data)
        detailed_results = []
        for top_result in search_results[:max_results]:
            # Construct a minimal details structure from the Discover response
            poster_path = top_result.get('poster_path')

            # The discover endpoint provides enough initial data
            movie_details = {
                'id': top_result.get('id'),
                'title': top_result.get('title'),
                'overview': top_result.get('overview'),
                'release_date': top_result.get('release_date'),
                'vote_average': top_result.get('vote_average'),
                'popularity': top_result.get('popularity'),
                # Discover result often lacks full genre list, but we can manage
                'genres': [{'name': genre_name.capitalize()}],
                'poster_url': f"{POSTER_BASE_URL}{poster_path}" if poster_path else None
            }
            detailed_results.append(movie_details)
            print(f"  ... TMDB Search: Discovered movie '{movie_details['title']}' (ID: {movie_details['id']})")

        return detailed_results

    except requests.exceptions.RequestException as e:
        print(f"❌ TMDb Connection/HTTP Error: {e}")
        return []
    except Exception as e:
        print(f"❌ Unexpected error during TMDb discover: {e}")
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

        # --- NEW LOGIC: CHECK FOR GOOGLE PRIORITY KEYWORDS ---
        # If the query contains a high-context, low-TMDb-compatibility keyword, use Google Search immediately.
        use_google_priority = any(kw in tmdb_keyword.lower() for kw in GOOGLE_PRIORITY_KEYWORDS)

        if use_google_priority:
            print(
                f"  ... Priority keyword '{tmdb_keyword}' detected. Bypassing TMDb search for Google Search Fallback.")
            # B. TMDb Fallback skipped, trigger Google Search grounding
            # Continue to the Google Search block below (where it's handled outside the if/else)
            tmdb_data_list = []
        else:
            # MODIFIED: Search for multiple related movies using TMDb
            tmdb_data_list = search_tmdb_fallback(tmdb_keyword, max_results=k)

        if tmdb_data_list:
            print(f"✅ Found {len(tmdb_data_list)} movies via TMDb fallback. Starting cache and re-search.")

            # --- CACHE-ON-DEMAND & USE FOUND RESULTS ---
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
                        # This ensures the new movies are used in the final recommendation context.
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

            # OPTIMIZATION: Use the movies found via TMDb as the context
            if temp_cached_context:
                relevant_sql_results = temp_cached_context

                print(
                    f"  ... Found {len(relevant_sql_results)} relevant movies via TMDb caching. Bypassing vector re-search.")

        else:
            # --- GOOGLE SEARCH FALLBACK (executed if TMDb was skipped or failed) ---
            print("❌ TMDb Fallback also failed to find a relevant movie. Attempting Google Search Fallback.")

            # Call the new function to get structured JSON from Google Search
            search_data = call_gemini_search_fallback(user_query)

            llm_response = search_data.get('recommendation_text',
                                           f"I couldn't find structured information for '{user_query}'.")

            # Map the structured JSON movies to the Pydantic model for the frontend
            fallback_movies = [
                MovieRecommendation(
                    title=m.get('title', 'N/A'),
                    year=m.get('year', 'N/A'),
                    overview=m.get('overview', 'No summary available.'),
                    # FIX: Safely parse rating, treating the string 'N/A' or empty strings as None
                    rating=_safe_float_conversion(m.get('rating')),  # NEW helper function applied here
                    poster_url=m.get('poster_url')
                )
                for m in search_data.get('movies', [])
            ]

            # Return the LLM's text response and the structured cards
            return RecommendationResponse(
                recommendation_text=llm_response,
                movies=fallback_movies
            )

    # Step 3B: Process the final set of relevant results (either from initial query or TMDb Fallback)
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
        # Final Fallback should be caught above by Google Search, but this handles edge cases.
        llm_response = f"I couldn't find any movie matching '{user_query}'. Try a more general theme, like 'dark comedy' or 'space adventure'."
    else:
        # Step 4: LLM Generation
        llm_response = call_gemini_rag(context_str, user_query)

    # Step 5: Format Final Response
    return RecommendationResponse(
        recommendation_text=llm_response,
        movies=response_movies
    )


# --- NEW UTILITY FOR RATING CLEANUP ---
def _safe_float_conversion(rating_str: Any) -> Optional[float]:
    """
    Safely converts a rating string (which may contain extra text like '/5' or 'N/A') to a float.
    """
    if rating_str is None or not isinstance(rating_str, str):
        return None

    # Clean the string by removing common non-numeric suffixes
    clean_str = rating_str.strip().replace('/5', '').replace('/10', '').replace(' ', '')

    if not clean_str or clean_str.lower() in ['n/a', 'na']:
        return None

    try:
        # Check if the remaining string is numeric
        return float(clean_str)
    except ValueError:
        # Handle cases where the string is still malformed (e.g., 'IMDb8.5')
        # Try to extract the first set of digits/decimals
        import re
        match = re.search(r'[\d\.]+', clean_str)
        if match:
            try:
                return float(match.group(0))
            except ValueError:
                return None
        return None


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
