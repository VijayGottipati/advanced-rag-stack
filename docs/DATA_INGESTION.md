# Data Ingestion System

This document describes the comprehensive data ingestion system that connects your RAG application to real-world datasets and web content.

## Overview

The data ingestion system supports multiple data sources:

- **ArXiv Research Papers** - Academic papers with complex terminology and LaTeX
- **BIRD-SQL Dataset** - Text-to-SQL examples with database schemas  
- **StackOverflow/GitHub Issues** - Code discussions and Q&A with snippets
- **Firecrawl Web Search** - Real-time web content crawling and search

## Architecture

### Core Components

1. **Data Connectors** (`core/data_connectors.py`)
   - Individual connectors for each data source
   - Async generators for memory-efficient streaming
   - Automatic metadata extraction and formatting

2. **Ingestion Pipeline** (`core/data_connectors.py`)
   - Orchestrates data flow from sources to RAG engine
   - Batch processing and indexing
   - Error handling and recovery

3. **API Endpoints** (`api/data_ingestion.py`)
   - RESTful endpoints for data ingestion
   - Bulk operations and status monitoring
   - Integration with existing RAG system

4. **Configuration** (`core/config.py`)
   - Centralized settings for all data sources
   - API keys and limits
   - Processing parameters

## Installation

### Dependencies

Add these to your `requirements.txt`:

```txt
# Datasets and Web Scraping
datasets>=2.16.0
huggingface_hub>=0.20.0
firecrawl-py>=0.0.19

# Document Processing (optional)
unstructured[pdf]==0.11.6
```

### API Keys

Set up your API keys in `.env` (see `.env.example` at the repo root). Do not commit real tokens.

```bash
FIRECRAWL_API_KEY=your_firecrawl_key
HUGGINGFACE_TOKEN=your_huggingface_token
```

## Usage

### Starting the System

```bash
cd backend
python main.py
```

Visit `http://localhost:8000/docs` for interactive API documentation.

### API Endpoints

#### Individual Data Sources

**ArXiv Papers**
```bash
POST /api/v1/data/ingest/arxiv
{
  "categories": ["cs.AI", "cs.LG"],
  "limit": 100
}
```

**BIRD-SQL Examples**
```bash
POST /api/v1/data/ingest/bird-sql
{
  "difficulty": "moderate",
  "limit": 100
}
```

**StackOverflow Posts**
```bash
POST /api/v1/data/ingest/stackoverflow
{
  "tags": ["python", "machine-learning"],
  "limit": 100
}
```

**Web Search**
```bash
POST /api/v1/data/ingest/web-search
{
  "queries": ["machine learning trends 2024"],
  "max_results_per_query": 10
}
```

#### Bulk Ingestion

```bash
POST /api/v1/data/ingest/bulk
{
  "arxiv_config": {
    "categories": ["cs.AI"],
    "limit": 50
  },
  "bird_sql_config": {
    "difficulty": "challenging",
    "limit": 50
  },
  "stackoverflow_config": {
    "tags": ["python"],
    "limit": 50
  },
  "web_search_config": {
    "queries": ["AI trends 2024"],
    "max_results_per_query": 5
  },
  "index_to_rag": true
}
```

#### System Information

```bash
GET /api/v1/data/sources
GET /api/v1/data/status
```

## Data Sources Details

### ArXiv Research Papers

**Dataset**: `ccdv/arxiv-papers` from Hugging Face

**Features**:
- Academic papers with full text and abstracts
- LaTeX content and mathematical formulas
- Category filtering (cs.AI, cs.LG, math.AG, etc.)
- Metadata: title, authors, publication date, DOI

**Use Cases**:
- Academic research queries
- Complex technical concepts
- Mathematical and scientific content
- Literature review and analysis

**Example Categories**:
- `cs.AI` - Artificial Intelligence
- `cs.LG` - Machine Learning
- `cs.CL` - Computation and Language
- `math.AG` - Algebraic Geometry
- `physics.astro-ph` - Astrophysics

### BIRD-SQL Dataset

**Dataset**: `bird-sql/bird-sql` from Hugging Face

**Features**:
- Text-to-SQL examples with natural language questions
- Database schemas and table structures
- SQL query solutions
- Difficulty levels: simple, moderate, challenging
- Execution results and performance metrics

**Use Cases**:
- SQL query generation
- Database question answering
- Text-to-SQL model training
- Enterprise data analysis

**Example Structure**:
```text
Question: "How many customers are from California?"
Schema: [table definitions]
SQL: SELECT COUNT(*) FROM customers WHERE state = 'CA'
```

### StackOverflow/GitHub Issues

**Dataset**: Various programming Q&A datasets

**Features**:
- Real programming questions and answers
- Code snippets and examples
- Multiple programming languages
- Problem-solving discussions
- Best practices and patterns

**Use Cases**:
- Code generation and debugging
- Programming tutorials
- Technical problem solving
- Best practice recommendations

**Supported Languages**:
- Python, JavaScript, Java, C++
- SQL, HTML, CSS
- Framework-specific queries

### Firecrawl Web Search

**Service**: Firecrawl API for web scraping

**Features**:
- Real-time web content extraction
- Search and crawl functionality
- Content cleaning and formatting
- Markdown output
- Metadata extraction

**Use Cases**:
- Current events and news
- Product documentation
- Technical blog posts
- Real-time information
- Website content analysis

**Example Queries**:
- "latest AI developments 2024"
- "Python best practices guide"
- "machine learning tutorials"
- "web development trends"

## Configuration

### Dataset Limits

```python
# Dataset Configuration
ARXIV_MAX_PAPERS: int = 100
BIRDSQL_MAX_EXAMPLES: int = 100
STACKOVERFLOW_MAX_POSTS: int = 100
WEB_SEARCH_MAX_RESULTS: int = 50
DATA_INGESTION_BATCH_SIZE: int = 50
```

### Processing Parameters

```python
# RAG Configuration
CHUNK_SIZE: int = 512
CHUNK_OVERLAP: int = 50
TOP_K_RETRIEVAL: int = 50
TOP_K_RERANK: int = 3
```

## Advanced Features

### Multi-Vector Indexing

The system supports different vector types for optimal retrieval:

- **Text vectors** - Semantic content understanding
- **Table vectors** - Structured data recognition  
- **Image summary vectors** - Visual content description

### Contextual Retrieval

Each chunk is contextualized with document information:
```text
"This is from 'Paper Title'. [chunk content]"
```

### Adaptive Vector Selection

The system automatically selects the best vector space based on query content:
- Table queries → table vectors
- Image queries → image summary vectors
- Text queries → text vectors

### Speculative Reranking

Cross-encoder reranking for precise result ordering:
- Initial retrieval: 50 candidates
- Reranking: Top 3 most relevant
- Confidence scoring and filtering

## Monitoring and Observability

### Opik Integration

Track ingestion metrics and performance:
```python
OPIK_API_KEY="your-opik-key"
OPIK_PROJECT_NAME="advanced-rag-system"
```

### Metrics Tracked

- Document ingestion counts per source
- Processing time and throughput
- Indexing success rates
- Error rates and types
- Vector search performance

## Troubleshooting

### Common Issues

1. **Missing Dependencies**
   ```bash
   pip install datasets unstructured[pdf] firecrawl-py
   ```

2. **API Key Issues**
   - Verify Firecrawl API key is valid
   - Check HuggingFace token permissions
   - Ensure environment variables are set

3. **Memory Issues**
   - Reduce batch size in configuration
   - Use streaming for large datasets
   - Monitor system resources

4. **Network Issues**
   - Check internet connectivity
   - Verify API endpoints are accessible
   - Consider rate limiting

### Debug Mode

Enable detailed logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Performance Optimization

### Batch Processing

- Process documents in configurable batches
- Parallel processing where possible
- Memory-efficient streaming

### Caching

- Vector embeddings are cached
- Document metadata is stored
- Search results are optimized

### Scaling

- Horizontal scaling with multiple workers
- Distributed vector databases
- Load balancing for API endpoints

## Security Considerations

### API Key Management

- Store keys in environment variables
- Rotate keys regularly
- Monitor usage and costs

### Data Privacy

- Filter sensitive information
- Comply with data usage policies
- Consider data residency requirements

### Access Control

- Implement authentication for API endpoints
- Rate limiting for expensive operations
- Audit logging for data access

## Future Enhancements

### Planned Features

1. **Additional Data Sources**
   - Reddit discussions
   - Twitter/X datasets
   - News article archives
   - Scientific databases

2. **Advanced Processing**
   - Multi-language support
   - Image and video content
   - Audio transcription
   - Real-time streaming

3. **Improved Search**
   - Hybrid search algorithms
   - Query expansion
   - Personalization
   - Context-aware retrieval

4. **Better Integration**
   - GUI for data management
   - Automated scheduling
   - Data quality metrics
   - A/B testing framework

## Contributing

To add new data sources:

1. Create connector class in `core/data_connectors.py`
2. Implement async generator interface
3. Add API endpoints in `api/data_ingestion.py`
4. Update configuration in `core/config.py`
5. Add tests and documentation

## Support

For issues and questions:

1. Check the troubleshooting section
2. Review the API documentation
3. Monitor system logs
4. Check the GitHub issues

---

This data ingestion system provides a comprehensive foundation for building production-ready RAG applications with diverse, real-world data sources.
