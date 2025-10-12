import os
import time
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool
from dotenv import load_dotenv

load_dotenv()

SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL")
USE_NULLPOOL = os.getenv("USE_NULLPOOL", "false").lower() == "true"


# --- Retry Decorator for Neon Connection Stability ---
def retry_engine_creation(max_retries=5, delay=3):
    """Retries engine creation if NeonDB times out (useful for free-tier)."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    print(f"⚠️ [Attempt {attempt}/{max_retries}] Database connection failed: {e}")
                    if attempt == max_retries:
                        raise
                    time.sleep(delay)
        return wrapper
    return decorator


@retry_engine_creation()
def create_neon_engine():
    """Create NeonDB engine with automatic retry and minimal pool configuration."""
    if USE_NULLPOOL:
        return create_engine(
            SQLALCHEMY_DATABASE_URL,
            pool_pre_ping=True,
            poolclass=NullPool
        )
    else:
        return create_engine(
            SQLALCHEMY_DATABASE_URL,
            pool_pre_ping=True,
            pool_size=2,        # small pool for Neon free tier
            max_overflow=5,     # small burst allowance
            pool_recycle=1800,
            pool_timeout=30,
        )


# Use retry-enabled engine creation
engine = create_neon_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Dependency to provide a DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
