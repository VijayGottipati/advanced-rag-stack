from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum

class MessageType(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"

class DocumentType(str, Enum):
    PDF = "pdf"
    TEXT = "text"
    WEB = "web"
    ARXIV = "arxiv"

class ChatMessage(BaseModel):
    content: str
    type: MessageType
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Optional[Dict[str, Any]] = None

class DocumentMetadata(BaseModel):
    title: Optional[str] = None
    source: str
    doc_type: DocumentType
    page_number: Optional[int] = None
    chunk_index: int
    url: Optional[str] = None
    author: Optional[str] = None
    published_date: Optional[datetime] = None

class RetrievedDocument(BaseModel):
    content: str
    metadata: DocumentMetadata
    score: float
    vector_type: Optional[str] = None  # text, table, image_summary

class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    conversation_history: Optional[List[ChatMessage]] = None
    use_reranking: bool = True
    top_k: int = Field(default=3, ge=1, le=10)
    search_web: bool = False
    target_url: Optional[str] = None

class RAGResponse(BaseModel):
    answer: str
    sources: List[RetrievedDocument]
    query: str
    processing_time: float
    model_used: str = Field(..., protected_namespaces=())
    token_usage: Optional[Dict[str, int]] = None
    metadata: Optional[Dict[str, Any]] = None

class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    chunks_processed: int
    processing_time: float
    message: str

class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: datetime
    components: Dict[str, str]

class VectorSearchRequest(BaseModel):
    query: str
    collection_name: str = "documents"
    vector_type: Optional[str] = None  # text, table, image_summary
    limit: int = Field(default=10, ge=1, le=100)
    use_reranking: bool = False
    filters: Optional[Dict[str, Any]] = None

class VectorSearchResponse(BaseModel):
    results: List[RetrievedDocument]
    total_found: int
    search_time: float
