from pydantic_settings import BaseSettings
from typing import Optional
import os

class Settings(BaseSettings):
    # API Configuration
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "Advanced RAG System"
    VERSION: str = "1.0.0"
    
    # Security (set via env in production)
    SECRET_KEY: str = "change-me-in-production"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    
    # Database
    DATABASE_URL: str = "postgresql://user:password@localhost/rag_db"
    REDIS_URL: str = "redis://localhost:6379"
    
    # Vector Database
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_PATH: Optional[str] = None  # Use remote Qdrant
    
    # ML Models
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
    LLM_MODEL: str = "TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ"
    
    # vLLM Configuration
    MAX_MODEL_LEN: int = 2048  # Reduced for TinyLlama
    GPU_MEMORY_UTILIZATION: float = 0.6  # Reduced for smaller model
    QUANTIZATION: str = "awq"
    
    # External APIs (set in .env — do not commit real keys)
    FIRECRAWL_API_KEY: Optional[str] = None
    HUGGINGFACE_TOKEN: Optional[str] = None
    
    # Observability
    OPIK_API_KEY: Optional[str] = None
    OPIK_PROJECT_NAME: str = "advanced-rag-system"
    
    # File Processing
    UPLOAD_DIR: str = "./data/uploads"
    MAX_FILE_SIZE: int = 50 * 1024 * 1024  # 50MB
    
    # RAG Configuration
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    TOP_K_RETRIEVAL: int = 50
    TOP_K_RERANK: int = 3
    
    # Dataset Configuration
    ARXIV_MAX_PAPERS: int = 100
    BIRDSQL_MAX_EXAMPLES: int = 100
    STACKOVERFLOW_MAX_POSTS: int = 100
    WEB_SEARCH_MAX_RESULTS: int = 50
    DATA_INGESTION_BATCH_SIZE: int = 50
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
