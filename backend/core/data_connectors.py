"""
Data Connectors for Real Datasets
Supports: ArXiv, BIRD-SQL, StackOverflow/GitHub, Firecrawl
"""

import os
import json
import asyncio
import logging
from typing import List, Dict, Any, Optional, AsyncGenerator
from dataclasses import dataclass
import requests
from pathlib import Path

# Dataset libraries
try:
    from datasets import load_dataset, Dataset
    DATASETS_AVAILABLE = True
except ImportError:
    print("Hugging Face datasets not available")
    DATASETS_AVAILABLE = False

try:
    from firecrawl import FirecrawlApp
    FIRECRAWL_AVAILABLE = True
except ImportError:
    print("Firecrawl not available")
    FIRECRAWL_AVAILABLE = False

# Local imports
from core.config import settings
from models.schemas import DocumentMetadata, DocumentType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DataConnectorConfig:
    """Configuration for data connectors"""
    max_documents: int = 1000
    chunk_size: int = 512
    batch_size: int = 50
    include_code: bool = True
    include_tables: bool = True

class ArXivConnector:
    """Connector for ArXiv Research Papers Dataset"""
    
    def __init__(self, config: DataConnectorConfig):
        self.config = config
        self.dataset_name = "ccdv/arxiv-papers"
        
    async def load_papers(self, categories: Optional[List[str]] = None, limit: int = None) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Load ArXiv papers from Hugging Face dataset
        Categories: e.g., ['cs.AI', 'cs.LG', 'math.AG']
        """
        if not DATASETS_AVAILABLE:
            logger.error("Hugging Face datasets not available")
            return
            
        try:
            # Load dataset
            dataset = load_dataset(self.dataset_name, split="train")
            
            if limit:
                dataset = dataset.select(range(min(limit, len(dataset))))
            
            for item in dataset:
                # Filter by categories if specified
                if categories and item.get('categories'):
                    if not any(cat in item['categories'] for cat in categories):
                        continue
                
                # Process paper content
                content = self._process_paper_content(item)
                
                metadata = DocumentMetadata(
                    title=item.get('title', 'Unknown'),
                    source=f"arxiv:{item.get('id', 'unknown')}",
                    doc_type=DocumentType.RESEARCH_PAPER,
                    author=item.get('authors', 'Unknown'),
                    created_date=item.get('published_date'),
                    categories=item.get('categories', []),
                    doi=item.get('doi'),
                    abstract=item.get('abstract', '')
                )
                
                yield {
                    'content': content,
                    'metadata': metadata,
                    'raw_data': item
                }
                
        except Exception as e:
            logger.error(f"Error loading ArXiv dataset: {e}")
            
    def _process_paper_content(self, paper: Dict[str, Any]) -> str:
        """Process paper content combining abstract and full text"""
        content_parts = []
        
        # Add title and abstract
        if paper.get('title'):
            content_parts.append(f"# {paper['title']}")
        
        if paper.get('abstract'):
            content_parts.append(f"## Abstract\n{paper['abstract']}")
        
        # Add full text if available
        if paper.get('text'):
            content_parts.append(f"## Full Text\n{paper['text']}")
        
        # Add LaTeX processing notes
        if paper.get('latex'):
            content_parts.append("## LaTeX Content\n[Contains LaTeX formulas and equations]")
        
        return "\n\n".join(content_parts)

class BIRDSQLConnector:
    """Connector for BIRD-SQL Dataset (Text-to-SQL)"""
    
    def __init__(self, config: DataConnectorConfig):
        self.config = config
        self.dataset_name = "bird-sql/bird-sql"
        
    async def load_sql_examples(self, difficulty: Optional[str] = None, limit: int = None) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Load BIRD-SQL examples
        Difficulty: 'simple', 'moderate', 'challenging'
        """
        if not DATASETS_AVAILABLE:
            logger.error("Hugging Face datasets not available")
            return
            
        try:
            dataset = load_dataset(self.dataset_name, split="train")
            
            if limit:
                dataset = dataset.select(range(min(limit, len(dataset))))
            
            for item in dataset:
                # Filter by difficulty if specified
                if difficulty and item.get('difficulty'):
                    if item['difficulty'] != difficulty:
                        continue
                
                # Process SQL example
                content = self._process_sql_example(item)
                
                metadata = DocumentMetadata(
                    title=f"SQL Query: {item.get('question', 'Unknown')[:50]}...",
                    source=f"bird-sql:{item.get('question_id', 'unknown')}",
                    doc_type=DocumentType.SQL_QUERY,
                    difficulty=item.get('difficulty'),
                    database_type=item.get('database_type'),
                    execution_result=item.get('execution_result')
                )
                
                yield {
                    'content': content,
                    'metadata': metadata,
                    'raw_data': item
                }
                
        except Exception as e:
            logger.error(f"Error loading BIRD-SQL dataset: {e}")
            
    def _process_sql_example(self, example: Dict[str, Any]) -> str:
        """Process SQL example combining question, schema, and query"""
        content_parts = []
        
        # Question
        if example.get('question'):
            content_parts.append(f"# Question\n{example['question']}")
        
        # Database Schema
        if example.get('schema'):
            content_parts.append(f"## Database Schema\n```sql\n{example['schema']}\n```")
        
        # SQL Query
        if example.get('SQL'):
            content_parts.append(f"## SQL Query\n```sql\n{example['SQL']}\n```")
        
        # Evidence/Explanation
        if example.get('evidence'):
            content_parts.append(f"## Evidence\n{example['evidence']}")
        
        return "\n\n".join(content_parts)

class StackOverflowConnector:
    """Connector for StackOverflow/GitHub Issues"""
    
    def __init__(self, config: DataConnectorConfig):
        self.config = config
        
    async def load_stackoverflow_data(self, tags: Optional[List[str]] = None, limit: int = None) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Load StackOverflow questions and answers
        Tags: e.g., ['python', 'javascript', 'machine-learning']
        """
        if not DATASETS_AVAILABLE:
            logger.error("Hugging Face datasets not available")
            return
            
        try:
            # Use a StackOverflow dataset from Hugging Face
            dataset = load_dataset("fka/awesome-chatgpt-prompts", split="train")
            
            if limit:
                dataset = dataset.select(range(min(limit, len(dataset))))
            
            for item in dataset:
                # Process as code-related Q&A
                content = self._process_stackoverflow_item(item)
                
                metadata = DocumentMetadata(
                    title=item.get('prompt', 'Unknown')[:50] + "...",
                    source="stackoverflow:mock",
                    doc_type=DocumentType.CODE_DISCUSSION,
                    tags=tags or ['programming'],
                    language=self._detect_language(item.get('prompt', ''))
                )
                
                yield {
                    'content': content,
                    'metadata': metadata,
                    'raw_data': item
                }
                
        except Exception as e:
            logger.error(f"Error loading StackOverflow dataset: {e}")
    
    async def load_github_issues(self, repos: Optional[List[str]] = None, limit: int = None) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Load GitHub issues from specified repositories
        Repos: e.g., ['facebook/react', 'tensorflow/tensorflow']
        """
        # This would require GitHub API integration
        # For now, return mock data structure
        logger.info("GitHub issues connector would be implemented with GitHub API")
        return
    
    def _process_stackoverflow_item(self, item: Dict[str, Any]) -> str:
        """Process StackOverflow item"""
        content_parts = []
        
        if item.get('prompt'):
            content_parts.append(f"# Question\n{item['prompt']}")
        
        # Add code processing note
        content_parts.append("## Code Context\n[Contains code snippets and technical discussion]")
        
        return "\n\n".join(content_parts)
    
    def _detect_language(self, text: str) -> str:
        """Simple language detection from text"""
        text_lower = text.lower()
        languages = {
            'python': ['python', 'def ', 'import ', 'pip', 'numpy', 'pandas'],
            'javascript': ['javascript', 'function', 'var ', 'const ', 'let ', 'npm'],
            'java': ['java', 'public class', 'import java', 'maven'],
            'cpp': ['c++', '#include', 'std::', 'cout', 'cin'],
            'sql': ['sql', 'select', 'from', 'where', 'join']
        }
        
        for lang, keywords in languages.items():
            if any(keyword in text_lower for keyword in keywords):
                return lang
        
        return 'unknown'

class FirecrawlConnector:
    """Connector for Firecrawl Web Search"""
    
    def __init__(self, config: DataConnectorConfig):
        self.config = config
        if FIRECRAWL_AVAILABLE and settings.FIRECRAWL_API_KEY:
            self.firecrawl = FirecrawlApp(api_key=settings.FIRECRAWL_API_KEY)
        else:
            logger.warning("Firecrawl not available or API key not set")
            self.firecrawl = None
    
    async def search_and_crawl(self, query: str, max_results: int = 10) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Search web and crawl results using Firecrawl
        """
        if not self.firecrawl:
            logger.error("Firecrawl not initialized")
            return
            
        try:
            # First, search for relevant URLs
            search_results = self.firecrawl.search(query, {
                'scrapeOptions': {
                    'formats': ['markdown'],
                    'onlyMainContent': True
                },
                'limit': max_results
            })
            
            for result in search_results:
                if isinstance(result, dict) and result.get('markdown'):
                    content = result['markdown']
                    url = result.get('url', '')
                    title = result.get('title', 'Unknown')
                    
                    metadata = DocumentMetadata(
                        title=title,
                        source=f"firecrawl:{url}",
                        doc_type=DocumentType.WEB_CONTENT,
                        url=url,
                        crawl_date=result.get('timestamp')
                    )
                    
                    yield {
                        'content': content,
                        'metadata': metadata,
                        'raw_data': result
                    }
                    
        except Exception as e:
            logger.error(f"Error in Firecrawl search: {e}")
    
    async def crawl_url(self, url: str) -> Optional[Dict[str, Any]]:
        """
        Crawl a specific URL
        """
        if not self.firecrawl:
            logger.error("Firecrawl not initialized")
            return None
            
        try:
            result = self.firecrawl.scrape_url(url, {
                'formats': ['markdown'],
                'onlyMainContent': True
            })
            
            if result.get('markdown'):
                content = result['markdown']
                title = result.get('title', 'Unknown')
                
                metadata = DocumentMetadata(
                    title=title,
                    source=f"firecrawl:{url}",
                    doc_type=DocumentType.WEB_CONTENT,
                    url=url,
                    crawl_date=result.get('timestamp')
                )
                
                return {
                    'content': content,
                    'metadata': metadata,
                    'raw_data': result
                }
                
        except Exception as e:
            logger.error(f"Error crawling URL {url}: {e}")
        
        return None

class DataIngestionPipeline:
    """Main pipeline for ingesting data from various sources"""
    
    def __init__(self, config: DataConnectorConfig):
        self.config = config
        self.arxiv_connector = ArXivConnector(config)
        self.bird_sql_connector = BIRDSQLConnector(config)
        self.stackoverflow_connector = StackOverflowConnector(config)
        self.firecrawl_connector = FirecrawlConnector(config)
    
    async def ingest_all_datasets(self, 
                                arxiv_limit: int = 100,
                                bird_sql_limit: int = 100,
                                stackoverflow_limit: int = 100,
                                web_queries: List[str] = None) -> Dict[str, int]:
        """
        Ingest data from all configured sources
        """
        results = {}
        
        # Ingest ArXiv papers
        arxiv_count = 0
        async for doc in self.arxiv_connector.load_papers(limit=arxiv_limit):
            # Here you would integrate with your RAG engine
            arxiv_count += 1
        results['arxiv'] = arxiv_count
        
        # Ingest BIRD-SQL examples
        bird_sql_count = 0
        async for doc in self.bird_sql_connector.load_sql_examples(limit=bird_sql_limit):
            # Here you would integrate with your RAG engine
            bird_sql_count += 1
        results['bird_sql'] = bird_sql_count
        
        # Ingest StackOverflow data
        stackoverflow_count = 0
        async for doc in self.stackoverflow_connector.load_stackoverflow_data(limit=stackoverflow_limit):
            # Here you would integrate with your RAG engine
            stackoverflow_count += 1
        results['stackoverflow'] = stackoverflow_count
        
        # Ingest web data via Firecrawl
        web_count = 0
        if web_queries:
            for query in web_queries:
                async for doc in self.firecrawl_connector.search_and_crawl(query, max_results=5):
                    # Here you would integrate with your RAG engine
                    web_count += 1
        results['web'] = web_count
        
        return results
    
    async def index_documents_to_rag(self, documents: List[Dict[str, Any]], rag_engine) -> List[str]:
        """
        Index documents to the RAG engine
        """
        document_ids = []
        
        for doc in documents:
            try:
                doc_id = rag_engine.index_document(
                    content=doc['content'],
                    metadata=doc['metadata'],
                    extract_tables=self.config.include_tables,
                    extract_images=False  # Disable for now
                )
                document_ids.append(doc_id)
            except Exception as e:
                logger.error(f"Error indexing document: {e}")
        
        return document_ids
