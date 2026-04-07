# Advanced RAG System - Setup Guide

## 🚀 Complete Setup Instructions

### 1. System Requirements

**Hardware:**
- NVIDIA GPU with 16GB+ VRAM (RTX 4090/A100 recommended)
- 32GB+ RAM
- 500GB+ SSD storage
- Multi-core CPU (8+ cores recommended)

**Software:**
- Ubuntu 20.04+ / Windows 10+ / macOS 12+
- Docker & Docker Compose
- Python 3.10+
- Node.js 18+
- Git

### 2. API Keys Setup

#### 2.1 Firecrawl API (Web Scraping)
```bash
# 1. Visit https://firecrawl.dev
# 2. Sign up with GitHub/Google
# 3. Get API key from dashboard
# 4. Key format: fc-xxxxxxxxx
```

#### 2.2 Hugging Face Token (Model Access)
```bash
# 1. Visit https://huggingface.co
# 2. Create account
# 3. Request access to Llama-3 models:
#    - https://huggingface.co/meta-llama/Llama-3-8B-Instruct
# 4. Generate read token: Settings > Access Tokens
# 5. Token format: hf_xxxxxxxxxx
```

#### 2.3 Opik API (Observability)
```bash
# 1. Visit https://comet.com/signup
# 2. Create free account
# 3. Get API key from profile settings
# 4. Note your workspace name
```

### 3. Environment Configuration

```bash
# Clone repository
git clone <repository-url>
cd advanced-rag-system

# Copy environment template
cp .env.example .env

# Edit .env file
nano .env
```

**Fill in your API keys:**
```env
FIRECRAWL_API_KEY=fc-your-key-here
HUGGINGFACE_TOKEN=hf-your-token-here
OPIK_API_KEY=your-opik-key-here
```

### 4. Docker Deployment (Recommended)

#### 4.1 Install Docker
```bash
# Ubuntu/Debian
sudo apt update
sudo apt install docker.io docker-compose-plugin

# Add user to docker group
sudo usermod -aG docker $USER
newgrp docker
```

#### 4.2 Launch Services
```bash
# Start all services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f backend
```

#### 4.3 Verify Services
```bash
# Check backend health
curl http://localhost:8000/

# Check frontend
curl http://localhost:3000/

# Check Qdrant
curl http://localhost:6333/collections
```

### 5. Local Development Setup

#### 5.1 Backend Setup
```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Start backend server
python main.py
```

#### 5.2 Frontend Setup
```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

### 6. First Run Verification

#### 6.1 Test Backend API
```bash
# Health check
curl http://localhost:8000/

# System info
curl http://localhost:8000/info

# API documentation
# Visit: http://localhost:8000/docs
```

#### 6.2 Test Frontend
```bash
# Open browser
http://localhost:3000

# Features to test:
# 1. Chat interface
# 2. PDF upload
# 3. System info panel
# 4. Source citations
```

### 7. Sample Usage

#### 7.1 Chat with Documents
```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is PagedAttention and how does it work?",
    "use_reranking": true,
    "top_k": 3
  }'
```

#### 7.2 Upload PDF
```bash
curl -X POST "http://localhost:8000/api/v1/upload" \
  -F "file=@document.pdf" \
  -F "title=Research Paper"
```

#### 7.3 Web Scraping
```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Summarize the content",
    "target_url": "https://example.com/article",
    "search_web": true
  }'
```

### 8. Performance Optimization

#### 8.1 GPU Memory Management
```python
# Adjust in .env for your GPU
GPU_MEMORY_UTILIZATION=0.8  # Reduce if OOM errors
MAX_MODEL_LEN=4096          # Reduce for memory constraints
```

#### 8.2 Batch Processing
```python
# For high-throughput scenarios
TOP_K_RETRIEVAL=100         # Increase candidates
TOP_K_RERANK=5              # Increase final results
```

### 9. Monitoring Setup

#### 9.1 Opik Dashboard
```bash
# After setting OPIK_API_KEY in .env
# Metrics automatically tracked:
# - Request latency
# - Token usage
# - Retrieval accuracy
# - Cost analysis
```

#### 9.2 System Monitoring
```bash
# Docker stats
docker stats

# GPU usage
nvidia-smi

# Memory usage
free -h
```

### 10. Troubleshooting

#### 10.1 Common Issues

**GPU Out of Memory:**
```bash
# Reduce GPU memory utilization
export GPU_MEMORY_UTILIZATION=0.6

# Use smaller model
LLM_MODEL=TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ
```

**Model Download Fails:**
```bash
# Check Hugging Face token
echo $HUGGINGFACE_TOKEN

# Verify model access
# Visit: https://huggingface.co/meta-llama/Llama-3-8B-Instruct
```

**Firecrawl Rate Limits:**
```bash
# Check API key
curl -H "Authorization: Bearer $FIRECRAWL_API_KEY" \
     https://api.firecrawl.dev/v1/status
```

#### 10.2 Debug Mode
```bash
# Enable debug logging
export LOG_LEVEL=debug

# Run backend with debug
python main.py --log-level DEBUG
```

### 11. Production Deployment

#### 11.1 Security Setup
```bash
# Generate secure secret key
python -c "import secrets; print(secrets.token_urlsafe(32))"

# Update .env
SECRET_KEY=your-generated-secret-key
```

#### 11.2 SSL Configuration
```bash
# Generate SSL certificates
certbot --nginx -d yourdomain.com

# Update nginx configuration
# See nginx.conf template
```

#### 11.3 Scaling
```bash
# Kubernetes deployment
kubectl apply -f k8s/

# Horizontal scaling
kubectl scale deployment backend --replicas=3
```

### 12. Next Steps

1. **Upload sample documents** to test RAG capabilities
2. **Experiment with queries** to test agentic routing
3. **Monitor performance** in Opik dashboard
4. **Fine-tune parameters** for your use case
5. **Deploy to production** when ready

### 13. Support

For issues:
1. Check logs: `docker-compose logs backend`
2. Verify API keys in .env
3. Check GPU availability: `nvidia-smi`
4. Review troubleshooting section above

---

**🎉 Congratulations! Your Advanced RAG System is ready!**
