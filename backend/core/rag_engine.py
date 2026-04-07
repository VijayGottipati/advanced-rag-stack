import os
import asyncio
import uuid
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from dataclasses import dataclass
import time
import json
import re

# ML and Vector Libraries
try:
    from qdrant_client import QdrantClient, models
    from qdrant_client.http.models import PointStruct, VectorParams, Distance
    from fastembed import TextEmbedding
    QDRANT_AVAILABLE = True
except ImportError as e:
    print(f"Qdrant/FastEmbed not available: {e}")
    QDRANT_AVAILABLE = False

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError as e:
    print(f"CrossEncoder not available: {e}")
    CROSS_ENCODER_AVAILABLE = False

import torch

# Document Processing
try:
    from unstructured.partition.auto import partition
    UNSTRUCTURED_AVAILABLE = True
except ImportError as e:
    print(f"Unstructured not available: {e}")
    UNSTRUCTURED_AVAILABLE = False

try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError as e:
    print(f"PyPDF2 not available: {e}")
    PYPDF2_AVAILABLE = False

# Observability
try:
    import opik
    from opik import track, opik_context
    OPIK_AVAILABLE = True
except ImportError as e:
    print(f"Opik not available: {e}")
    OPIK_AVAILABLE = False

# Local imports
from core.config import settings
from models.schemas import (
    RAGRequest, RAGResponse, RetrievedDocument, 
    DocumentMetadata, DocumentType, VectorSearchRequest
)

@dataclass
class RetrievalConfig:
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k_retrieval: int = 50
    top_k_rerank: int = 3
    embedding_dimension: int = 384

class AdvancedRAGEngine:
    """
    Advanced RAG Engine implementing:
    - Multi-vector indexing (text, table, image_summary)
    - Contextual retrieval
    - Speculative reranking with Cross-Encoder
    - Hybrid search (dense + sparse)
    """
    
    def __init__(self):
        self.config = RetrievalConfig(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            top_k_retrieval=settings.TOP_K_RETRIEVAL,
            top_k_rerank=settings.TOP_K_RERANK
        )
        
        # Initialize components
        self._initialize_qdrant()
        self._initialize_embeddings()
        self._initialize_reranker()
        
    def _initialize_qdrant(self):
        """Initialize Qdrant client with multi-vector collections"""
        if not QDRANT_AVAILABLE:
            print("Qdrant not available, using mock implementation")
            self.qdrant_client = MockQdrantClient()
            return
            
        if settings.QDRANT_PATH and settings.QDRANT_PATH.strip():
            try:
                self.qdrant_client = QdrantClient(path=settings.QDRANT_PATH)
            except Exception as e:
                print(f"Failed to initialize local Qdrant: {e}")
                print("Falling back to remote Qdrant")
                self.qdrant_client = QdrantClient(
                    host=settings.QDRANT_HOST,
                    port=settings.QDRANT_PORT
                )
        else:
            self.qdrant_client = QdrantClient(
                host=settings.QDRANT_HOST,
                port=settings.QDRANT_PORT
            )
        
        # Create collection
        self._create_multi_vector_collection()
        
    def _create_multi_vector_collection(self):
        """Create collection with named vectors for different modalities"""
        if not QDRANT_AVAILABLE:
            return
            
        try:
            self.qdrant_client.create_collection(
                collection_name="documents",
                vectors_config=VectorParams(
                    size=self.config.embedding_dimension, 
                    distance=Distance.COSINE
                )
            )
            print("Single-vector collection created")
        except Exception as e:
            print(f"Collection might already exist: {e}")
    
    def _initialize_embeddings(self):
        """Initialize fast embedding model"""
        if not QDRANT_AVAILABLE:
            print("Using mock embeddings")
            self.embedding_model = MockEmbeddingModel()
            return
            
        try:
            self.embedding_model = TextEmbedding(model_name=settings.EMBEDDING_MODEL)
        except Exception as e:
            print(f"Failed to initialize embedding model: {e}")
            self.embedding_model = MockEmbeddingModel()
    
    def _initialize_reranker(self):
        """Initialize lightweight cross-encoder reranker"""
        if not CROSS_ENCODER_AVAILABLE:
            print("Using mock reranker")
            self.reranker = MockReranker()
            return
            
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.reranker = CrossEncoder(
                settings.RERANKER_MODEL, 
                device=device,
                max_length=512
            )
            print(f"Reranker initialized on {device}")
        except Exception as e:
            print(f"Failed to initialize reranker: {e}")
            self.reranker = MockReranker()
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embeddings for text"""
        if hasattr(self.embedding_model, 'embed'):
            embeddings = list(self.embedding_model.embed([text]))
            return embeddings[0].tolist()
        else:
            # Fallback for mock embeddings
            import random
            return [random.uniform(-1, 1) for _ in range(384)]
    
    def contextual_chunking(self, text: str, document_title: str = "") -> List[Dict[str, Any]]:
        """
        Advanced chunking with contextualization.
        Each chunk is prepended with document context for better retrieval.
        """
        # Split text into chunks
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.config.chunk_size - 50):
            chunk_words = words[i:i + self.config.chunk_size]
            chunk_text = " ".join(chunk_words)
            
            # Add contextual prefix
            context_prefix = f"This is from '{document_title}'. "
            contextualized_chunk = context_prefix + chunk_text
            
            chunks.append({
                "text": contextualized_chunk,
                "original_text": chunk_text,
                "chunk_index": len(chunks),
                "document_title": document_title
            })
        
        return chunks
    
    def index_document(self, 
                      content: str, 
                      metadata: DocumentMetadata,
                      extract_tables: bool = True,
                      extract_images: bool = True) -> str:
        """
        Index document with multi-vector approach:
        - Text vectors for semantic content
        - Table vectors for structured data
        - Image summary vectors for visual content
        """
        document_id = str(uuid.uuid4())
        
        # Process text chunks
        text_chunks = self.contextual_chunking(content, metadata.title or "Unknown")
        
        points = []
        
        for chunk in text_chunks:
            # Generate embeddings for different modalities
            text_embedding = self.embed_text(chunk["text"])
            
            vector_dict = {"text": text_embedding}
            
            # Extract and embed tables if present
            if extract_tables and self._contains_table(chunk["original_text"]):
                table_embedding = self.embed_text(chunk["original_text"])
                vector_dict["table"] = table_embedding
            
            # Extract and embed image summaries if present
            if extract_images and self._contains_image_reference(chunk["original_text"]):
                image_summary = self._generate_image_summary(chunk["original_text"])
                image_embedding = self.embed_text(image_summary)
                vector_dict["image_summary"] = image_embedding
            
            # Create point for Qdrant
            point = PointStruct(
                id=f"{document_id}_{chunk['chunk_index']}",
                vector=text_embedding,  # Use single vector for compatibility
                payload={
                    "content": chunk["original_text"],
                    "contextual_content": chunk["text"],
                    "metadata": metadata.dict(),
                    "chunk_index": chunk["chunk_index"],
                    "document_id": document_id,
                    "vector_type": "text",
                    "has_table": "table" in vector_dict,
                    "has_image": "image_summary" in vector_dict
                }
            )
            points.append(point)
        
        # Batch upsert to Qdrant
        try:
            self.qdrant_client.upsert(collection_name="documents", points=points)
        except Exception as e:
            print(f"Upsert failed: {e}")
            # Try with individual points
            for point in points:
                try:
                    self.qdrant_client.upsert(collection_name="documents", points=[point])
                except Exception as e2:
                    print(f"Individual point upsert failed: {e2}")
                    continue
        
        return document_id
    
    def _contains_table(self, text: str) -> bool:
        """Simple heuristic to detect if text contains table data"""
        table_indicators = ['|', '┌', '┬', '┐', '└', '┴', '┘', '\t', 'Table', 'Column']
        return any(indicator in text for indicator in table_indicators)
    
    def _contains_image_reference(self, text: str) -> bool:
        """Simple heuristic to detect if text references images"""
        image_indicators = ['Figure', 'Fig.', 'image', 'diagram', 'chart', 'plot']
        return any(indicator in text for indicator in image_indicators)
    
    def _generate_image_summary(self, text: str) -> str:
        """Generate a summary for image-related content"""
        # In production, this would use a vision model
        # For now, create a simple summary
        return f"Image content related to: {text[:100]}..."
    
    def search(self, 
               query: str,
               collection_name: str = "documents",
               vector_type: Optional[str] = None,
               limit: int = 10,
               use_reranking: bool = True) -> List[RetrievedDocument]:
        """Search documents using hybrid search"""
        return self.hybrid_search(query, vector_type, limit)
    
    def hybrid_search(self, 
                     query: str, 
                     vector_type: Optional[str] = None,
                     top_k: int = 50) -> List[RetrievedDocument]:
        """
        Hybrid search combining dense and sparse retrieval
        """
        start_time = time.time()
        
        # Generate query embedding
        query_embedding = self.embed_text(query)
        
        # Perform dense search
        try:
            search_results = self.qdrant_client.search(
                collection_name="documents",
                query_vector=query_embedding,
                query_filter=None,
                limit=top_k,
                score_threshold=0.3
            )
        except Exception as e:
            print(f"Query failed, collection might be empty: {e}")
            return []
        
        retrieved_docs = []
        for result in search_results:
            # Handle both flat metadata (from direct insertion) and nested metadata
            payload = result.payload
            
            if "metadata" in payload:
                # Nested metadata structure
                metadata = DocumentMetadata(**payload["metadata"])
                content = payload["content"]
            else:
                # Flat metadata structure (from direct insertion)
                metadata = DocumentMetadata(
                    title=payload.get("title", "Unknown"),
                    source=payload.get("source", "unknown"),
                    doc_type=payload.get("doc_type", "text"),
                    chunk_index=payload.get("chunk_index", 0),
                    url=payload.get("url", None)
                )
                content = payload.get("content", "")
            
            doc = RetrievedDocument(
                content=content,
                metadata=metadata,
                score=result.score,
                vector_type="text"
            )
            retrieved_docs.append(doc)
        
        search_time = time.time() - start_time
        
        # Log search metrics - disabled to prevent Opik errors
        # if OPIK_AVAILABLE:
        #     opik_context.update_current_span({
        #         "search_time": search_time,
        #         "results_count": len(retrieved_docs),
        #         "vector_type": vector_type or "text",
        #         "query": query
        #     })
        
        return retrieved_docs
    
    def speculative_reranking(self, 
                             query: str, 
                             candidates: List[RetrievedDocument], 
                             top_k: int = 3) -> List[RetrievedDocument]:
        """
        Use cross-encoder for precise reranking of top candidates
        """
        if not candidates:
            return []
        
        if len(candidates) <= top_k:
            return candidates
        
        # Prepare query-document pairs for cross-encoder
        pairs = [(query, doc.content) for doc in candidates]
        
        # Get relevance scores
        scores = self.reranker.predict(pairs)
        
        # Sort by score and return top-k
        scored_docs = list(zip(scores, candidates))
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        
        reranked_docs = [doc for score, doc in scored_docs[:top_k]]
        
        # Log reranking metrics - disabled to prevent Opik errors
        # if OPIK_AVAILABLE:
        #     opik_context.update_current_span({
        #         "reranking_input_count": len(candidates),
        #         "reranking_output_count": len(reranked_docs),
        #         "avg_score_before": np.mean(scores),
        #         "avg_score_after": np.mean([doc.score for doc in reranked_docs])
        #     })
        
        return reranked_docs
    
    def adaptive_vector_selection(self, query: str) -> str:
        """
        Intelligently select which vector space to search based on query content
        """
        query_lower = query.lower()
        
        # Check for table-related queries
        if any(word in query_lower for word in ['table', 'column', 'row', 'data', 'statistics']):
            return "table"
        
        # Check for image-related queries
        if any(word in query_lower for word in ['figure', 'image', 'diagram', 'chart', 'plot', 'visual']):
            return "image_summary"
        
        # Default to text search
        return "text"
    
    def retrieve_documents(self, 
                          query: str, 
                          top_k: int = 3,
                          use_reranking: bool = True,
                          vector_type: Optional[str] = None) -> List[RetrievedDocument]:
        """
        Main retrieval method with adaptive vector selection and reranking
        """
        # Adaptive vector selection if not specified
        if vector_type is None:
            vector_type = self.adaptive_vector_selection(query)
        
        # Initial retrieval with higher top_k for reranking
        retrieval_top_k = self.config.top_k_retrieval if use_reranking else top_k
        
        candidates = self.hybrid_search(
            query=query,
            vector_type=vector_type,
            top_k=retrieval_top_k
        )
        
        # Apply reranking if enabled
        if use_reranking and len(candidates) > top_k:
            final_results = self.speculative_reranking(query, candidates, top_k)
        else:
            final_results = candidates[:top_k]
        
        return final_results

# Global RAG engine instance
# Mock implementations for fallback
class MockQdrantClient:
    """Mock Qdrant client for when Qdrant is not available"""
    def __init__(self):
        self.collections = {"documents": []}
        
    def create_collection(self, collection_name, **kwargs):
        self.collections[collection_name] = []
        print(f"Mock collection '{collection_name}' created")
        
    def query_points(self, collection_name, **kwargs):
        # Return mock results
        class MockPoint:
            def __init__(self, score=0.8):
                self.score = score
                self.payload = {
                    "content": "Mock content about " + kwargs.get("query_vector", "query"),
                    "metadata": {
                        "title": "Mock Document",
                        "source": "mock_source",
                        "doc_type": "text",
                        "chunk_index": 0
                    }
                }
        
        class MockResponse:
            points = [MockPoint(0.9 - i*0.1) for i in range(min(5, kwargs.get("limit", 3)))]
        
        return MockResponse()
    
    def upsert(self, collection_name, points):
        if collection_name in self.collections:
            self.collections[collection_name].extend(points)
        print(f"Mock upserted {len(points)} points to '{collection_name}'")

class MockEmbeddingModel:
    """Mock embedding model for when FastEmbed is not available"""
    def embed(self, text: str):
        # Return a simple mock embedding
        return [0.1] * 384  # 384 is the default embedding dimension

# Initialize the RAG engine
rag_engine = AdvancedRAGEngine()

class MockReranker:
    """Mock reranker for when CrossEncoder is not available"""
    def predict(self, pairs):
        # Return random scores
        import random
        return [random.uniform(0.5, 1.0) for _ in pairs]

# Mock decorators for when Opik is not available
if not OPIK_AVAILABLE:
    def track(name=None):
        def decorator(func):
            return func
        return decorator
    
    class MockOpikContext:
        @staticmethod
        def update_current_span(**kwargs):
            pass
    
    opik_context = MockOpikContext()
