from typing import List, Optional
from pydantic import BaseModel, Field

# --- Pydantic Schemas ---

class MovieRecommendation(BaseModel):
    """Schema for a single recommended movie."""
    # Data fields correspond to the movie information retrieved from the database
    title: str
    year: str
    overview: str
    rating: Optional[float]
    poster_url: Optional[str]


class RAGQuery(BaseModel):
    """Schema for the incoming user query to the /recommend endpoint."""
    user_query: str = Field(..., description="The user's natural language request for a movie recommendation.")
    k: int = Field(5, description="Number of semantic matches to retrieve from the vector database.", ge=1, le=20)


class RecommendationResponse(BaseModel):
    """Schema for the final API response sent back to the client."""
    recommendation_text: str
    movies: List[MovieRecommendation] = Field(default_factory=list)
