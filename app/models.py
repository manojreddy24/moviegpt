from sqlalchemy import Column, Integer, Text, Date, TIMESTAMP, Float, func, text, UniqueConstraint, ForeignKey
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import relationship
from database import Base, engine, SessionLocal  # <-- Updated import from 'db_connector'

# Import pgvector for vector embeddings
try:
    from pgvector.sqlalchemy import Vector
except ImportError:
    print("⚠️ pgvector not found. Please install it via: pip install pgvector")


    class Vector:
        def __init__(self, dimension: int):
            pass

# Configuration for embedding size
VECTOR_DIMENSION = 384  # Adjust according to embedding model used (e.g., all-MiniLM-L6-v2)


# ----------------------------------------------------------------------
# 1️⃣ MOVIES TABLE — stores core metadata
# ----------------------------------------------------------------------
class Movie(Base):
    __tablename__ = 'movies'

    id = Column(Integer, primary_key=True, index=True)
    tmdb_id = Column(Integer, unique=True, nullable=False)
    title = Column(Text, nullable=False)
    overview = Column(Text)
    genres = Column(Text)
    release_date = Column(Date)
    poster_url = Column(Text)
    rating = Column(Float)
    popularity = Column(Float)

    created_at = Column(TIMESTAMP(timezone=True), default=func.now())
    last_accessed = Column(TIMESTAMP(timezone=True), default=func.now(), onupdate=func.now())

    # Relationship: one movie can have multiple embeddings (different models)
    embeddings = relationship('MovieEmbedding', back_populates='movie', cascade='all, delete')

    def __repr__(self):
        return f"<Movie(id={self.id}, title='{self.title}', tmdb_id={self.tmdb_id})>"


# ----------------------------------------------------------------------
# 2️⃣ MOVIE_EMBEDDINGS TABLE — stores vector embeddings separately
# ----------------------------------------------------------------------
class MovieEmbedding(Base):
    __tablename__ = 'movie_embeddings'
    # ✅ Prevent duplicate embeddings for the same movie/model combo
    __table_args__ = (
        UniqueConstraint('movie_id', 'model_name', name='unique_embedding_per_model'),
    )

    id = Column(Integer, primary_key=True, index=True)
    movie_id = Column(Integer, ForeignKey('movies.id', ondelete='CASCADE'))
    embedding = Column(Vector(VECTOR_DIMENSION))
    model_name = Column(Text)
    inserted_at = Column(TIMESTAMP(timezone=True), default=func.now())

    # Relationship back to Movie
    movie = relationship('Movie', back_populates='embeddings')

    def __repr__(self):
        return f"<MovieEmbedding(movie_id={self.movie_id}, model='{self.model_name}')>"


# ----------------------------------------------------------------------
# 3️⃣ MOVIE_CACHE_LOG TABLE — records TMDb API usage and caching
# ----------------------------------------------------------------------
class MovieCacheLog(Base):
    __tablename__ = 'movie_cache_log'

    id = Column(Integer, primary_key=True, index=True)
    tmdb_id = Column(Integer, nullable=False)
    endpoint = Column(Text, nullable=False)
    cache_status = Column(Text, default='cached')  # cached / fetched / refreshed
    response_time_ms = Column(Float)
    fetched_at = Column(TIMESTAMP(timezone=True), default=func.now())

    def __repr__(self):
        return f"<MovieCacheLog(tmdb_id={self.tmdb_id}, status={self.cache_status})>"


# ----------------------------------------------------------------------
# 4️⃣ MOVIE_AUDIT TABLE — maintains audit trail for DB operations
# ----------------------------------------------------------------------
class MovieAudit(Base):
    __tablename__ = 'movie_audit'

    id = Column(Integer, primary_key=True, index=True)
    tmdb_id = Column(Integer, nullable=True)
    operation = Column(Text)  # insert / update / delete / refresh
    status = Column(Text)  # success / failure
    message = Column(Text)
    executed_at = Column(TIMESTAMP(timezone=True), default=func.now())

    def __repr__(self):
        return f"<MovieAudit(tmdb_id={self.tmdb_id}, operation={self.operation}, status={self.status})>"


# ----------------------------------------------------------------------
# PGVECTOR INITIALIZATION — ensures extension and indexing are set up
# ----------------------------------------------------------------------
def init_pgvector_extension(db_session: SessionLocal):
    try:
        with db_session.bind.connect() as conn:
            # Ensure the vector extension is enabled
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))

            # Create HNSW index for fast vector search (cosine similarity)
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS movie_embeddings_hnsw
                ON movie_embeddings USING hnsw (embedding vector_cosine_ops);
            """))
            conn.commit()
            print("✅ pgvector extension enabled and HNSW index created.")
    except ProgrammingError as e:
        print(f"❌ SQL Error while initializing pgvector: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")


# ----------------------------------------------------------------------
# TABLE CREATION WRAPPER
# ----------------------------------------------------------------------
def create_all_tables():
    try:
        Base.metadata.create_all(bind=engine)
        print("✅ All tables created successfully.")
    except Exception as e:
        print(f"❌ Error creating tables: {e}")


# ----------------------------------------------------------------------
# MAIN EXECUTION
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("--- Starting Full Database Setup ---")
    db = SessionLocal()
    init_pgvector_extension(db)
    create_all_tables()
    db.close()
    print("--- Setup Complete ---")
