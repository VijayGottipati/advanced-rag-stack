import os
import json
import asyncio
from typing import Dict, Any, List, Optional
import time

# Web scraping (optional)
try:
    from firecrawl import FirecrawlApp
    FIRECRAWL_AVAILABLE = True
except ImportError as e:
    print(f"Firecrawl not available: {e}")
    FIRECRAWL_AVAILABLE = False

# Observability (optional)
try:
    import opik
    from opik import track, opik_context
    OPIK_AVAILABLE = True
except ImportError as e:
    print(f"Opik not available: {e}")
    OPIK_AVAILABLE = False

# Local imports (optional)
try:
    from core.config import settings
    SETTINGS_AVAILABLE = True
except ImportError as e:
    print(f"Settings not available: {e}")
    SETTINGS_AVAILABLE = False

try:
    from core.inference import inference_engine
    INFERENCE_ENGINE_AVAILABLE = True
except ImportError as e:
    print(f"Inference engine not available: {e}")
    INFERENCE_ENGINE_AVAILABLE = False

try:
    from models.schemas import DocumentType
    SCHEMAS_AVAILABLE = True
except ImportError as e:
    print(f"Schemas not available: {e}")
    SCHEMAS_AVAILABLE = False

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

class AgenticRouter:
    """
    Intelligent router that decides which tools to use based on user queries.
    Implements function calling with structured outputs.
    """
    
    def __init__(self):
        self.router_prompt = self._setup_router_prompt()
        self.firecrawl_app = None
        if FIRECRAWL_AVAILABLE and SETTINGS_AVAILABLE and settings.FIRECRAWL_API_KEY:
            self.firecrawl_app = FirecrawlApp(api_key=settings.FIRECRAWL_API_KEY)
            print("Firecrawl initialized")
        else:
            print("Firecrawl not available - using mock routing")
    
    def _setup_router_prompt(self) -> str:
        """Setup system prompt for routing agent"""
        return """You are an intelligent routing agent for an advanced RAG system. Based on user query, decide which tool to use.

Available Tools:
1. 'arxiv' - Use for machine learning, AI, physics, mathematics, or deep technical research queries
2. 'web' - Use for real-time information, current events, or when user provides a specific URL
3. 'pdf' - Use when user asks about uploaded PDF documents or mentions specific files
4. 'general' - Use for general knowledge questions or when no specific tool is needed

Analyze user query and respond with a JSON object:
{
    "tool": "tool_name",
    "reason": "brief explanation of why this tool was chosen",
    "refined_query": "optimized version of query for the selected tool",
    "confidence": 0.8
}

User Query: {query}"""
    
    @track(name="agentic_routing") if OPIK_AVAILABLE else lambda func: func
    def route_query(self, query: str, target_url: Optional[str] = None) -> Dict[str, Any]:
        """
        Route query to appropriate tool using LLM-based decision making
        """
        start_time = time.time()
        
        try:
            # Check for explicit URL mentions first
            if target_url or ("http" in query.lower() and any(domain in query.lower() for domain in ['.com', '.org', '.edu', '.gov'])):
                return {
                    "tool": "web",
                    "reason": "URL detected in query",
                    "refined_query": target_url or self._extract_url(query),
                    "confidence": 0.9
                }
            
            # Check for PDF-related keywords
            pdf_keywords = ['pdf', 'document', 'file', 'upload', 'paper', 'article']
            if any(keyword in query.lower() for keyword in pdf_keywords):
                return {
                    "tool": "pdf",
                    "reason": "PDF-related query detected",
                    "refined_query": query,
                    "confidence": 0.8
                }
            
            # Check for web/scraping keywords
            web_keywords = ['scrape', 'website', 'webpage', 'url', 'link', 'current', 'news', 'latest']
            if any(keyword in query.lower() for keyword in web_keywords):
                return {
                    "tool": "web",
                    "reason": "Web scraping query detected",
                    "refined_query": query,
                    "confidence": 0.8
                }
            
            # Check for academic/research keywords
            academic_keywords = ['research', 'paper', 'study', 'experiment', 'algorithm', 'model', 'neural', 'deep learning', 'machine learning']
            if any(keyword in query.lower() for keyword in academic_keywords):
                return {
                    "tool": "arxiv",
                    "reason": "Academic research query detected",
                    "refined_query": query,
                    "confidence": 0.8
                }
            
            # Use rule-based routing instead of LLM
            return self._llm_based_routing(query)
            
        except Exception as e:
            print(f"Routing failed: {e}")
            # Fallback to general search
            return {
                "tool": "general",
                "reason": "routing_failed_fallback",
                "refined_query": query,
                "confidence": 0.3
            }
    
    def _llm_based_routing(self, query: str) -> Dict[str, Any]:
        """
        Use rule-based routing instead of LLM to avoid JSON parsing issues
        """
        try:
            query_lower = query.lower()
            
            # Check for academic/research content
            if any(word in query_lower for word in ['research', 'paper', 'study', 'arxiv', 'publication', 'journal']):
                return {
                    "tool": "arxiv",
                    "reason": "academic_keywords",
                    "refined_query": query,
                    "confidence": 0.8
                }
            
            # Check for web scraping content
            if any(word in query_lower for word in ['scrape', 'website', 'url', 'http', 'www.', '.com']):
                return {
                    "tool": "web",
                    "reason": "web_keywords",
                    "refined_query": query,
                    "confidence": 0.8
                }
            
            # Check for PDF/document content
            if any(word in query_lower for word in ['pdf', 'document', 'file', 'upload', 'resume']):
                return {
                    "tool": "pdf",
                    "reason": "document_keywords",
                    "refined_query": query,
                    "confidence": 0.8
                }
            
            # Default to general
            return {
                "tool": "general",
                "reason": "default_fallback",
                "refined_query": query,
                "confidence": 0.5
            }
                
        except Exception as e:
            print(f"Rule-based routing failed: {e}")
            return {
                "tool": "general",
                "reason": "routing_error_fallback",
                "refined_query": query,
                "confidence": 0.1
            }
    
    def _validate_routing_response(self, response: Dict[str, Any], original_query: str) -> Dict[str, Any]:
        """Validate and clean LLM response"""
        try:
            if isinstance(response, dict):
                tool = response.get("tool", "general").lower()
                if tool not in ["arxiv", "web", "pdf", "general"]:
                    tool = "general"
                
                return {
                    "tool": tool,
                    "reason": response.get("reason", "automated_routing"),
                    "refined_query": response.get("refined_query", original_query),
                    "confidence": float(response.get("confidence", 0.5))
                }
            else:
                # Fallback for malformed response
                return {
                    "tool": "general",
                    "reason": "malformed_response_fallback",
                    "refined_query": original_query,
                    "confidence": 0.3
                }
        except Exception as e:
            print(f"Response validation failed: {e}")
            return {
                "tool": "general",
                "reason": "validation_failed_fallback",
                "refined_query": original_query,
                "confidence": 0.2
            }
    
    def _extract_url(self, text: str) -> str:
        """Extract URL from text"""
        import re
        url_pattern = r'https?://[^\s]+'
        match = re.search(url_pattern, text)
        return match.group(0) if match else text
    
    @track(name="web_scraping") if OPIK_AVAILABLE else lambda func: func
    async def scrape_web_content(self, url: str) -> Dict[str, Any]:
        """
        Scrape web content using Firecrawl
        """
        if not FIRECRAWL_AVAILABLE or not self.firecrawl_app:
            return {
                "success": False,
                "content": "Firecrawl not available",
                "title": "Error",
                "url": url
            }
        
        try:
            # Scrape the URL
            result = self.firecrawl_app.scrape(url)
            
            if result and 'markdown' in result:
                return {
                    "success": True,
                    "content": result['markdown'],
                    "title": result.get('title', url),
                    "url": url,
                    "metadata": result.get('metadata', {})
                }
            else:
                return {
                    "success": False,
                    "content": "Failed to scrape content",
                    "title": "Error",
                    "url": url
                }
                
        except Exception as e:
            print(f"Web scraping failed: {e}")
            return {
                "success": False,
                "content": f"Scraping error: {str(e)}",
                "title": "Error",
                "url": url
            }
    
    @track(name="tool_execution") if OPIK_AVAILABLE else lambda func: func
    async def execute_tool(self, tool: str, refined_query: str, target_url: Optional[str] = None) -> Dict[str, Any]:
        """
        Execute the selected tool
        """
        try:
            if tool == "web":
                if not target_url:
                    # Search for relevant URL first
                    if INFERENCE_ENGINE_AVAILABLE:
                        search_prompt = f"Find a relevant URL for: {refined_query}"
                        search_result = inference_engine.generate([search_prompt])[0]
                        # Extract URL from search result
                        target_url = self._extract_url(search_result)
                    else:
                        target_url = "https://example.com"  # Mock URL
                
                return await self.scrape_web_content(target_url)
            
            elif tool == "arxiv":
                return {
                    "success": True,
                    "content": f"ArXiv search for: {refined_query}. In a full implementation, this would search academic papers.",
                    "title": "ArXiv Search",
                    "url": None,
                    "tool": "arxiv"
                }
            
            elif tool == "pdf":
                return {
                    "success": True,
                    "content": f"PDF search for: {refined_query}. In a full implementation, this would search uploaded documents.",
                    "title": "PDF Search",
                    "url": None,
                    "tool": "pdf"
                }
            
            elif tool == "general":
                return {
                    "success": True,
                    "content": f"General knowledge response for: {refined_query}. Using built-in knowledge.",
                    "title": "General Knowledge",
                    "url": None,
                    "tool": "general"
                }
            
            else:
                return {
                    "success": False,
                    "content": f"Unknown tool: {tool}",
                    "title": "Error",
                    "url": None
                }
                
        except Exception as e:
            print(f"Tool execution failed: {e}")
            return {
                "success": False,
                "content": f"Tool execution error: {str(e)}",
                "title": "Error",
                "url": None
            }

# Global router instance
try:
    agentic_router = AgenticRouter()
except Exception as e:
    print(f"Failed to initialize router: {e}")
    # Mock router for fallback
    class MockRouter:
        def route_query(self, query: str, target_url: Optional[str] = None) -> Dict[str, Any]:
            # Simple keyword-based routing
            query_lower = query.lower()
            if any(keyword in query_lower for keyword in ['pdf', 'document', 'file']):
                return {"tool": "pdf", "reason": "PDF keyword detected", "refined_query": query, "confidence": 0.8}
            elif any(keyword in query_lower for keyword in ['web', 'scrape', 'url', 'link']):
                return {"tool": "web", "reason": "Web keyword detected", "refined_query": query, "confidence": 0.8}
            elif any(keyword in query_lower for keyword in ['research', 'paper', 'academic']):
                return {"tool": "arxiv", "reason": "Academic keyword detected", "refined_query": query, "confidence": 0.8}
            else:
                return {"tool": "general", "reason": "Default routing", "refined_query": query, "confidence": 0.5}
        
        async def execute_tool(self, tool: str, refined_query: str, target_url: Optional[str] = None) -> Dict[str, Any]:
            return {"success": True, "content": f"Mock {tool} execution for: {refined_query}", "title": f"Mock {tool}", "url": None}
    
    agentic_router = MockRouter()
