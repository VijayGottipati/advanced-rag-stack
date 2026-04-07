#!/usr/bin/env python3
"""
Manual script: exercise data connectors (ArXiv, datasets, Firecrawl, bulk).

Run from repo root or from backend/:
  python backend/scripts/test_data_ingestion.py
  python scripts/test_data_ingestion.py
"""
import asyncio
import os
import sys

_BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BACKEND_ROOT)
os.chdir(_BACKEND_ROOT)

from core.data_connectors import (
    DataIngestionPipeline,
    DataConnectorConfig
)
from core.config import settings
from core.rag_engine import rag_engine

async def test_arxiv_ingestion():
    """Test ArXiv data ingestion"""
    print("🔍 Testing ArXiv Data Ingestion...")
    
    config = DataConnectorConfig(
        max_documents=10,
        chunk_size=512,
        batch_size=5
    )
    
    pipeline = DataIngestionPipeline(config)
    
    try:
        documents = []
        async for doc in pipeline.arxiv_connector.load_papers(limit=5):
            documents.append(doc)
            print(f"   📄 Loaded: {doc['metadata'].title[:50]}...")
        
        print(f"   ✅ Successfully loaded {len(documents)} ArXiv papers")
        
        # Index to RAG
        if documents:
            doc_ids = await pipeline.index_documents_to_rag(documents, rag_engine)
            print(f"   📚 Indexed {len(doc_ids)} documents to RAG engine")
        
        return documents
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return []

async def test_bird_sql_ingestion():
    """Test BIRD-SQL data ingestion"""
    print("\n🔍 Testing BIRD-SQL Data Ingestion...")
    
    config = DataConnectorConfig(
        max_documents=10,
        chunk_size=512,
        batch_size=5
    )
    
    pipeline = DataIngestionPipeline(config)
    
    try:
        documents = []
        async for doc in pipeline.bird_sql_connector.load_sql_examples(limit=5):
            documents.append(doc)
            print(f"   📊 Loaded: {doc['metadata'].title[:50]}...")
        
        print(f"   ✅ Successfully loaded {len(documents)} BIRD-SQL examples")
        
        # Index to RAG
        if documents:
            doc_ids = await pipeline.index_documents_to_rag(documents, rag_engine)
            print(f"   📚 Indexed {len(doc_ids)} documents to RAG engine")
        
        return documents
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return []

async def test_stackoverflow_ingestion():
    """Test StackOverflow data ingestion"""
    print("\n🔍 Testing StackOverflow Data Ingestion...")
    
    config = DataConnectorConfig(
        max_documents=10,
        chunk_size=512,
        batch_size=5
    )
    
    pipeline = DataIngestionPipeline(config)
    
    try:
        documents = []
        async for doc in pipeline.stackoverflow_connector.load_stackoverflow_data(
            tags=['python', 'machine-learning'], 
            limit=5
        ):
            documents.append(doc)
            print(f"   💻 Loaded: {doc['metadata'].title[:50]}...")
        
        print(f"   ✅ Successfully loaded {len(documents)} StackOverflow posts")
        
        # Index to RAG
        if documents:
            doc_ids = await pipeline.index_documents_to_rag(documents, rag_engine)
            print(f"   📚 Indexed {len(doc_ids)} documents to RAG engine")
        
        return documents
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return []

async def test_firecrawl_ingestion():
    """Test Firecrawl web search ingestion"""
    print("\n🔍 Testing Firecrawl Web Search...")
    
    config = DataConnectorConfig(
        max_documents=10,
        chunk_size=512,
        batch_size=5
    )
    
    pipeline = DataIngestionPipeline(config)
    
    try:
        documents = []
        queries = ["machine learning trends 2024", "Python programming best practices"]
        
        for query in queries:
            print(f"   🌐 Searching: {query}")
            async for doc in pipeline.firecrawl_connector.search_and_crawl(query, max_results=2):
                documents.append(doc)
                print(f"   📄 Crawled: {doc['metadata'].title[:50]}...")
        
        print(f"   ✅ Successfully crawled {len(documents)} web pages")
        
        # Index to RAG
        if documents:
            doc_ids = await pipeline.index_documents_to_rag(documents, rag_engine)
            print(f"   📚 Indexed {len(doc_ids)} documents to RAG engine")
        
        return documents
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return []

async def test_bulk_ingestion():
    """Test bulk ingestion from all sources"""
    print("\n🚀 Testing Bulk Ingestion from All Sources...")
    
    config = DataConnectorConfig(
        max_documents=20,
        chunk_size=512,
        batch_size=5
    )
    
    pipeline = DataIngestionPipeline(config)
    
    try:
        results = await pipeline.ingest_all_datasets(
            arxiv_limit=3,
            bird_sql_limit=3,
            stackoverflow_limit=3,
            web_queries=["artificial intelligence"]
        )
        
        print(f"   ✅ Bulk ingestion completed:")
        for source, count in results.items():
            print(f"      - {source}: {count} documents")
        
        total = sum(results.values())
        print(f"   📊 Total documents processed: {total}")
        
        return results
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return {}

async def main():
    """Main test function"""
    print("🎯 Starting Data Ingestion Tests")
    print("=" * 50)
    
    print(f"🔧 Configuration:")
    print(f"   - ArXiv Max Papers: {settings.ARXIV_MAX_PAPERS}")
    print(f"   - BIRD-SQL Max Examples: {settings.BIRDSQL_MAX_EXAMPLES}")
    print(f"   - StackOverflow Max Posts: {settings.STACKOVERFLOW_MAX_POSTS}")
    print(f"   - Web Search Max Results: {settings.WEB_SEARCH_MAX_RESULTS}")
    print(f"   - Firecrawl API Key: {'✅ Set' if settings.FIRECRAWL_API_KEY else '❌ Not set'}")
    print(f"   - HuggingFace Token: {'✅ Set' if settings.HUGGINGFACE_TOKEN else '❌ Not set'}")
    
    # Test individual sources
    await test_arxiv_ingestion()
    await test_bird_sql_ingestion()
    await test_stackoverflow_ingestion()
    await test_firecrawl_ingestion()
    
    # Test bulk ingestion
    await test_bulk_ingestion()
    
    print("\n" + "=" * 50)
    print("🎉 Data Ingestion Tests Completed!")
    print("\n📝 Next Steps:")
    print("   1. Start the backend server: cd backend && python main.py")
    print("   2. Use the API endpoints to ingest data")
    print("   3. Test the RAG system with real data")
    print("   4. Check the API documentation: http://localhost:8000/docs")

if __name__ == "__main__":
    asyncio.run(main())
