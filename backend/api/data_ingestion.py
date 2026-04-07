"""
Data Ingestion API Endpoints
Endpoints for ingesting data from various sources
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import asyncio
import logging

# Local imports
from core.data_connectors import (
    DataIngestionPipeline, 
    DataConnectorConfig,
    ArXivConnector,
    BIRDSQLConnector,
    StackOverflowConnector,
    FirecrawlConnector
)
from core.rag_engine import rag_engine
from core.config import settings
from models.schemas import DocumentMetadata, DocumentType

router = APIRouter(prefix="/api/v1/data", tags=["data-ingestion"])
logger = logging.getLogger(__name__)

# Pydantic models for requests
class ArXivIngestionRequest(BaseModel):
    categories: Optional[List[str]] = Field(default=None, description="ArXiv categories e.g., ['cs.AI', 'cs.LG']")
    limit: int = Field(default=100, ge=1, le=1000, description="Number of papers to ingest")

class BIRDSQLIngestionRequest(BaseModel):
    difficulty: Optional[str] = Field(default=None, description="Difficulty level: 'simple', 'moderate', 'challenging'")
    limit: int = Field(default=100, ge=1, le=1000, description="Number of SQL examples to ingest")

class StackOverflowIngestionRequest(BaseModel):
    tags: Optional[List[str]] = Field(default=None, description="Tags e.g., ['python', 'javascript']")
    limit: int = Field(default=100, ge=1, le=1000, description="Number of posts to ingest")

class WebSearchIngestionRequest(BaseModel):
    queries: List[str] = Field(..., description="Search queries for web crawling")
    max_results_per_query: int = Field(default=10, ge=1, le=50, description="Max results per query")

class BulkIngestionRequest(BaseModel):
    arxiv_config: Optional[ArXivIngestionRequest] = None
    bird_sql_config: Optional[BIRDSQLIngestionRequest] = None
    stackoverflow_config: Optional[StackOverflowIngestionRequest] = None
    web_search_config: Optional[WebSearchIngestionRequest] = None
    index_to_rag: bool = Field(default=True, description="Whether to index to RAG engine")

class IngestionStatusResponse(BaseModel):
    status: str
    message: str
    documents_processed: Dict[str, int]
    document_ids: List[str] = []

# Global ingestion pipeline
ingestion_pipeline = DataIngestionPipeline(
    config=DataConnectorConfig(
        max_documents=1000,
        chunk_size=settings.CHUNK_SIZE,
        batch_size=settings.DATA_INGESTION_BATCH_SIZE,
        include_code=True,
        include_tables=True
    )
)

@router.post("/ingest/arxiv", response_model=IngestionStatusResponse)
async def ingest_arxiv_papers(request: ArXivIngestionRequest):
    """
    Ingest ArXiv research papers
    """
    try:
        documents = []
        async for doc in ingestion_pipeline.arxiv_connector.load_papers(
            categories=request.categories,
            limit=request.limit
        ):
            documents.append(doc)
        
        # Index to RAG if requested
        document_ids = []
        if documents:
            document_ids = await ingestion_pipeline.index_documents_to_rag(documents, rag_engine)
        
        return IngestionStatusResponse(
            status="success",
            message=f"Successfully ingested {len(documents)} ArXiv papers",
            documents_processed={"arxiv": len(documents)},
            document_ids=document_ids
        )
        
    except Exception as e:
        logger.error(f"Error ingesting ArXiv papers: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/ingest/bird-sql", response_model=IngestionStatusResponse)
async def ingest_bird_sql_examples(request: BIRDSQLIngestionRequest):
    """
    Ingest BIRD-SQL examples for Text-to-SQL
    """
    try:
        documents = []
        async for doc in ingestion_pipeline.bird_sql_connector.load_sql_examples(
            difficulty=request.difficulty,
            limit=request.limit
        ):
            documents.append(doc)
        
        # Index to RAG if requested
        document_ids = []
        if documents:
            document_ids = await ingestion_pipeline.index_documents_to_rag(documents, rag_engine)
        
        return IngestionStatusResponse(
            status="success",
            message=f"Successfully ingested {len(documents)} BIRD-SQL examples",
            documents_processed={"bird_sql": len(documents)},
            document_ids=document_ids
        )
        
    except Exception as e:
        logger.error(f"Error ingesting BIRD-SQL examples: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/ingest/stackoverflow", response_model=IngestionStatusResponse)
async def ingest_stackoverflow_posts(request: StackOverflowIngestionRequest):
    """
    Ingest StackOverflow posts and discussions
    """
    try:
        documents = []
        async for doc in ingestion_pipeline.stackoverflow_connector.load_stackoverflow_data(
            tags=request.tags,
            limit=request.limit
        ):
            documents.append(doc)
        
        # Index to RAG if requested
        document_ids = []
        if documents:
            document_ids = await ingestion_pipeline.index_documents_to_rag(documents, rag_engine)
        
        return IngestionStatusResponse(
            status="success",
            message=f"Successfully ingested {len(documents)} StackOverflow posts",
            documents_processed={"stackoverflow": len(documents)},
            document_ids=document_ids
        )
        
    except Exception as e:
        logger.error(f"Error ingesting StackOverflow posts: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/ingest/web-search", response_model=IngestionStatusResponse)
async def ingest_web_content(request: WebSearchIngestionRequest):
    """
    Ingest web content using Firecrawl search
    """
    try:
        documents = []
        
        for query in request.queries:
            async for doc in ingestion_pipeline.firecrawl_connector.search_and_crawl(
                query=query,
                max_results=request.max_results_per_query
            ):
                documents.append(doc)
        
        # Index to RAG if requested
        document_ids = []
        if documents:
            document_ids = await ingestion_pipeline.index_documents_to_rag(documents, rag_engine)
        
        return IngestionStatusResponse(
            status="success",
            message=f"Successfully ingested {len(documents)} web documents for {len(request.queries)} queries",
            documents_processed={"web": len(documents)},
            document_ids=document_ids
        )
        
    except Exception as e:
        logger.error(f"Error ingesting web content: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/ingest/bulk", response_model=IngestionStatusResponse)
async def bulk_ingestion(request: BulkIngestionRequest, background_tasks: BackgroundTasks):
    """
    Bulk ingestion from multiple sources
    """
    try:
        total_documents = {}
        all_document_ids = []
        
        # ArXiv ingestion
        if request.arxiv_config:
            arxiv_docs = []
            async for doc in ingestion_pipeline.arxiv_connector.load_papers(
                categories=request.arxiv_config.categories,
                limit=request.arxiv_config.limit
            ):
                arxiv_docs.append(doc)
            
            if request.index_to_rag and arxiv_docs:
                doc_ids = await ingestion_pipeline.index_documents_to_rag(arxiv_docs, rag_engine)
                all_document_ids.extend(doc_ids)
            
            total_documents["arxiv"] = len(arxiv_docs)
        
        # BIRD-SQL ingestion
        if request.bird_sql_config:
            bird_docs = []
            async for doc in ingestion_pipeline.bird_sql_connector.load_sql_examples(
                difficulty=request.bird_sql_config.difficulty,
                limit=request.bird_sql_config.limit
            ):
                bird_docs.append(doc)
            
            if request.index_to_rag and bird_docs:
                doc_ids = await ingestion_pipeline.index_documents_to_rag(bird_docs, rag_engine)
                all_document_ids.extend(doc_ids)
            
            total_documents["bird_sql"] = len(bird_docs)
        
        # StackOverflow ingestion
        if request.stackoverflow_config:
            so_docs = []
            async for doc in ingestion_pipeline.stackoverflow_connector.load_stackoverflow_data(
                tags=request.stackoverflow_config.tags,
                limit=request.stackoverflow_config.limit
            ):
                so_docs.append(doc)
            
            if request.index_to_rag and so_docs:
                doc_ids = await ingestion_pipeline.index_documents_to_rag(so_docs, rag_engine)
                all_document_ids.extend(doc_ids)
            
            total_documents["stackoverflow"] = len(so_docs)
        
        # Web search ingestion
        if request.web_search_config:
            web_docs = []
            for query in request.web_search_config.queries:
                async for doc in ingestion_pipeline.firecrawl_connector.search_and_crawl(
                    query=query,
                    max_results=request.web_search_config.max_results_per_query
                ):
                    web_docs.append(doc)
            
            if request.index_to_rag and web_docs:
                doc_ids = await ingestion_pipeline.index_documents_to_rag(web_docs, rag_engine)
                all_document_ids.extend(doc_ids)
            
            total_documents["web"] = len(web_docs)
        
        total_ingested = sum(total_documents.values())
        
        return IngestionStatusResponse(
            status="success",
            message=f"Successfully ingested {total_ingested} documents from {len(total_documents)} sources",
            documents_processed=total_documents,
            document_ids=all_document_ids
        )
        
    except Exception as e:
        logger.error(f"Error in bulk ingestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/sources")
async def list_data_sources():
    """
    List available data sources and their capabilities
    """
    return {
        "sources": {
            "arxiv": {
                "name": "ArXiv Research Papers",
                "description": "Academic papers with complex terminology and LaTeX",
                "supported_formats": ["text", "latex", "markdown"],
                "max_documents": settings.ARXIV_MAX_PAPERS,
                "categories": ["cs.AI", "cs.LG", "cs.CL", "math.AG", "physics.astro-ph"]
            },
            "bird_sql": {
                "name": "BIRD-SQL Dataset",
                "description": "Text-to-SQL examples with database schemas",
                "supported_formats": ["sql", "text", "schema"],
                "max_documents": settings.BIRDSQL_MAX_EXAMPLES,
                "difficulties": ["simple", "moderate", "challenging"]
            },
            "stackoverflow": {
                "name": "StackOverflow/GitHub Issues",
                "description": "Code discussions and Q&A with snippets",
                "supported_formats": ["code", "markdown", "text"],
                "max_documents": settings.STACKOVERFLOW_MAX_POSTS,
                "tags": ["python", "javascript", "java", "cpp", "sql", "machine-learning"]
            },
            "firecrawl": {
                "name": "Firecrawl Web Search",
                "description": "Web content crawling and search",
                "supported_formats": ["markdown", "html", "text"],
                "max_results": settings.WEB_SEARCH_MAX_RESULTS,
                "features": ["search", "url_crawl", "content_extraction"]
            }
        }
    }

@router.get("/status")
async def get_ingestion_status():
    """
    Get current ingestion status and statistics
    """
    try:
        # Get collection info from Qdrant
        if hasattr(rag_engine, 'qdrant_client') and hasattr(rag_engine.qdrant_client, 'get_collection'):
            try:
                collection_info = rag_engine.qdrant_client.get_collection("documents")
                total_points = collection_info.points_count
            except:
                total_points = 0
        else:
            total_points = 0
        
        return {
            "status": "ready",
            "total_indexed_documents": total_points,
            "available_sources": ["arxiv", "bird_sql", "stackoverflow", "firecrawl"],
            "rag_engine_status": "active",
            "config": {
                "chunk_size": settings.CHUNK_SIZE,
                "top_k_retrieval": settings.TOP_K_RETRIEVAL,
                "top_k_rerank": settings.TOP_K_RERANK
            }
        }
        
    except Exception as e:
        logger.error(f"Error getting status: {e}")
        raise HTTPException(status_code=500, detail=str(e))
