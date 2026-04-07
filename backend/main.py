from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import uvicorn
import asyncio
import time
import os
from typing import List, Optional
import uuid

# Observability (optional)
try:
    import opik
    OPIK_AVAILABLE = True
except ImportError:
    print("Opik not available - running without observability")
    OPIK_AVAILABLE = False

# Local imports
from core.config import settings
from models.schemas import (
    RAGRequest, RAGResponse, ChatMessage, MessageType,
    DocumentUploadResponse, HealthResponse, VectorSearchRequest,
    VectorSearchResponse, DocumentMetadata, DocumentType
)

# Import engines with error handling
try:
    from core.rag_engine import rag_engine
    RAG_ENGINE_AVAILABLE = True
except ImportError as e:
    print(f"RAG engine not available: {e}")
    RAG_ENGINE_AVAILABLE = False

try:
    from core.inference import inference_engine
    INFERENCE_ENGINE_AVAILABLE = True
except ImportError as e:
    print(f"Inference engine not available: {e}")
    INFERENCE_ENGINE_AVAILABLE = False

try:
    from core.router import agentic_router
    ROUTER_AVAILABLE = True
except ImportError as e:
    print(f"Router not available: {e}")
    ROUTER_AVAILABLE = False

try:
    from api.data_ingestion import router as data_router
    DATA_INGESTION_AVAILABLE = True
except ImportError as e:
    print(f"Data ingestion not available: {e}")
    DATA_INGESTION_AVAILABLE = False

# PDF processing
try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError as e:
    print(f"PyPDF2 not available: {e}")
    PYPDF2_AVAILABLE = False

# Initialize Opik if available
if OPIK_AVAILABLE and settings.OPIK_API_KEY:
    try:
        opik.configure(
            api_key=settings.OPIK_API_KEY,
            project_name=settings.OPIK_PROJECT_NAME
        )
    except Exception as err:
        print(f"Failed to initialize Opik: {err}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    print(f"{settings.PROJECT_NAME} v{settings.VERSION} starting up...")
    
    # Create upload directory
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    
    # Log system status
    print(f"System Status:")
    print(f"   - RAG Engine: {'Active' if RAG_ENGINE_AVAILABLE else 'Mock'}")
    print(f"   - Inference Engine: {'Active' if INFERENCE_ENGINE_AVAILABLE else 'Mock'}")
    print(f"   - Router: {'Active' if ROUTER_AVAILABLE else 'Mock'}")
    print(f"   - Data Ingestion: {'Active' if DATA_INGESTION_AVAILABLE else 'Mock'}")
    print(f"   - Opik: {'Configured' if OPIK_AVAILABLE and settings.OPIK_API_KEY else 'Not configured'}")
    
    if INFERENCE_ENGINE_AVAILABLE:
        try:
            model_info = inference_engine.get_model_info()
            print(f"Model Info: {model_info}")
        except Exception as e:
            print(f"Failed to get model info: {e}")
    
    print("Application ready!")
    
    yield
    
    # Shutdown
    print("Application shutting down...")

# Create FastAPI app
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Advanced RAG System with Multi-Vector Indexing and Agentic Routing",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state (only set if engines are available)
if RAG_ENGINE_AVAILABLE:
    app.state.rag_engine = rag_engine
if INFERENCE_ENGINE_AVAILABLE:
    app.state.inference_engine = inference_engine
if ROUTER_AVAILABLE:
    app.state.router = agentic_router
if DATA_INGESTION_AVAILABLE:
    app.include_router(data_router)


@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        timestamp=time.time(),
        components={
            "rag_engine": "active" if RAG_ENGINE_AVAILABLE else "mock",
            "inference_engine": "active" if INFERENCE_ENGINE_AVAILABLE else "mock", 
            "router": "active" if ROUTER_AVAILABLE else "mock",
            "data_ingestion": "active" if DATA_INGESTION_AVAILABLE else "mock",
            "qdrant": "connected" if RAG_ENGINE_AVAILABLE else "mock",
            "opik": "configured" if OPIK_AVAILABLE and settings.OPIK_API_KEY else "not_configured"
        }
    )

@app.get("/info")
async def get_system_info():
    """Get detailed system information"""
    model_info = {}
    if INFERENCE_ENGINE_AVAILABLE:
        try:
            model_info = inference_engine.get_model_info()
        except Exception as e:
            print(f"⚠️ Failed to get model info: {e}")
            model_info = {"model_name": "Mock Model", "status": "unavailable"}
    else:
        model_info = {"model_name": "Mock Model", "status": "unavailable"}
    
    return {
        "system": {
            "name": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "environment": "development"  # Could be from env vars
        },
        "models": {
            "llm": model_info,
            "embedding": settings.EMBEDDING_MODEL,
            "reranker": settings.RERANKER_MODEL
        },
        "features": {
            "multi_vector_indexing": RAG_ENGINE_AVAILABLE,
            "contextual_retrieval": RAG_ENGINE_AVAILABLE,
            "speculative_reranking": RAG_ENGINE_AVAILABLE,
            "agentic_routing": ROUTER_AVAILABLE,
            "web_scraping": bool(settings.FIRECRAWL_API_KEY) and ROUTER_AVAILABLE,
            "pdf_processing": True
        },
        "configuration": {
            "chunk_size": settings.CHUNK_SIZE,
            "top_k_retrieval": settings.TOP_K_RETRIEVAL,
            "top_k_rerank": settings.TOP_K_RERANK,
            "max_file_size": settings.MAX_FILE_SIZE
        }
    }

@app.post("/api/v1/chat", response_model=RAGResponse)
async def chat_endpoint(request: RAGRequest):
    """
    Main chat endpoint with advanced RAG capabilities
    """
    start_time = time.time()
    
    try:
        # Full implementation with all engines active
        # Step 1: Route the query
        routing_decision = agentic_router.route_query(
            query=request.query,
            target_url=request.target_url
        )
        
        tool = routing_decision["tool"]
        refined_query = routing_decision["refined_query"]
        
        # Step 2: Execute tool based on routing decision
        if tool == "web":
            tool_result = await agentic_router.execute_tool(
                tool=tool,
                refined_query=refined_query,
                target_url=request.target_url
            )
            
            if tool_result["success"]:
                # Index the web content and use it for RAG
                metadata = DocumentMetadata(
                    title=tool_result.get("title", "Web Content"),
                    source=tool_result["url"],
                    doc_type=DocumentType.WEB,
                    chunk_index=0,
                    url=tool_result["url"]
                )
                
                doc_id = rag_engine.index_document(
                    content=tool_result["content"],
                    metadata=metadata
                )
                
                # Retrieve using the web content
                sources = rag_engine.retrieve_documents(
                    query=request.query,
                    top_k=request.top_k,
                    use_reranking=request.use_reranking
                )
            else:
                sources = []
                web_content = tool_result["content"]
        
        elif tool in ["arxiv", "pdf", "general"]:
            # Use RAG engine for document retrieval
            sources = rag_engine.retrieve_documents(
                query=refined_query,
                top_k=request.top_k,
                use_reranking=request.use_reranking
            )
            web_content = None
        
        else:
            sources = []
            web_content = f"Unknown tool: {tool}"
        
        # Step 3: Generate response
        if sources or web_content:
            # Build context from sources
            if sources:
                context = "\n\n".join([
                    f"[Source: {doc.metadata.title}] {doc.content}"
                    for doc in sources
                ])
            else:
                context = web_content
            
            # Generate final answer
            final_prompt = f"""Context: {context}

Question: {request.query}

Provide a comprehensive and detailed answer based on the provided context. Include specific details, explanations, and examples where relevant. Structure your response with clear paragraphs and cover all important aspects mentioned in the context. If the context doesn't contain enough information, indicate that clearly."""
            
            responses = inference_engine.generate([final_prompt])
            answer = responses[0]
        else:
            # Fallback generation without retrieval
            fallback_prompt = f"""Question: {request.query}

Answer this question to the best of your ability. Note that no specific documents were retrieved for this query."""
            
            responses = inference_engine.generate([fallback_prompt])
            answer = responses[0]
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Create response
        response = RAGResponse(
            answer=answer,
            sources=sources,
            query=request.query,
            processing_time=processing_time,
            model_used=settings.LLM_MODEL,
            metadata={
                "tool_used": tool,
                "routing_confidence": routing_decision["confidence"],
                "reranking_used": request.use_reranking,
                "sources_count": len(sources)
            }
        )
        
        return response
        
    except Exception as e:
        print(f"Chat endpoint error: {str(e)}")
        print(f"Error type: {type(e)}")
        import traceback
        try:
            print(f"Full traceback: {traceback.format_exc()}")
        except UnicodeEncodeError:
            print("Unicode error in traceback - skipping detailed output")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/api/v1/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    title: Optional[str] = None
):
    """
    Upload and process PDF documents
    """
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    if file.size > settings.MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File too large")
    
    start_time = time.time()
    
    try:
        # Generate unique document ID
        document_id = str(uuid.uuid4())
        
        # Save file
        file_path = os.path.join(settings.UPLOAD_DIR, f"{document_id}.pdf")
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Process document in background
        background_tasks.add_task(
            process_uploaded_document,
            file_path=file_path,
            document_id=document_id,
            title=title or file.filename,
            original_filename=file.filename
        )
        
        processing_time = time.time() - start_time
        
        return DocumentUploadResponse(
            document_id=document_id,
            filename=file.filename,
            status="processing",
            chunks_processed=0,
            processing_time=processing_time,
            message="Document uploaded successfully and is being processed"
        )
        
    except Exception as e:
        print(f"Document upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

async def process_uploaded_document(
    file_path: str,
    document_id: str,
    title: str,
    original_filename: str
):
    """
    Background task to process uploaded PDF
    """
    try:
        # Extract text from PDF
        text_content = ""
        
        if PYPDF2_AVAILABLE:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text_content = ""
                
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text.strip():
                        text_content += f"\n\n--- Page {page_num + 1} ---\n{page_text}"
        else:
            text_content = f"Mock content for {original_filename}"
        
        # Create metadata
        if RAG_ENGINE_AVAILABLE:
            from models.schemas import DocumentMetadata, DocumentType
            metadata = DocumentMetadata(
                title=title,
                source=original_filename,
                doc_type=DocumentType.PDF,
                chunk_index=0,
                url=None
            )
            
            # Index the document
            doc_id = rag_engine.index_document(
                content=text_content,
                metadata=metadata,
                extract_tables=True,
                extract_images=True
            )
            
            print(f"Document processed: {document_id}")
        else:
            print(f"Mock processing: {document_id}")
        
        # Clean up uploaded file
        os.remove(file_path)
        
    except Exception as e:
        print(f"Document processing failed: {e}")

@app.post("/api/v1/search", response_model=VectorSearchResponse)
async def vector_search(request: VectorSearchRequest):
    """
    Direct vector search endpoint
    """
    try:
        start_time = time.time()
        
        # Perform search using RAG engine
        results = rag_engine.search(
            query=request.query,
            collection_name=request.collection_name,
            vector_type=request.vector_type,
            limit=request.limit,
            use_reranking=request.use_reranking
        )
        
        search_time = time.time() - start_time
        
        return VectorSearchResponse(
            results=results,
            total_found=len(results),
            search_time=search_time
        )
        
    except Exception as e:
        print(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.get("/api/v1/collections")
async def list_collections():
    """List available vector collections"""
    try:
        collections = rag_engine.qdrant_client.get_collections()
        return {"collections": [col.name for col in collections.collections]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list collections: {str(e)}")

@app.delete("/api/v1/collections/{collection_name}")
async def delete_collection(collection_name: str):
    """Delete a vector collection"""
    try:
        rag_engine.qdrant_client.delete_collection(collection_name)
        return {"message": f"Collection {collection_name} deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete collection: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,  # Disable reload to avoid Qdrant conflicts
        log_level="info"
    )
