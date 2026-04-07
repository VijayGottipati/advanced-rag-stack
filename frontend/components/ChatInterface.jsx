import React, { useState, useRef, useEffect } from 'react';
import { Send, Paperclip, Upload, Search, Settings, Info, FileText, Globe, Brain } from 'lucide-react';
import { apiEndpoints } from '../utils/api';
import ChatMessage from './ChatMessage';
import DocumentUpload from './DocumentUpload';
import SystemInfo from './SystemInfo';

const ChatInterface = () => {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [showUpload, setShowUpload] = useState(false);
  const [showInfo, setShowInfo] = useState(false);
  const [systemInfo, setSystemInfo] = useState(null);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  useEffect(() => {
    // Load system info on component mount
    apiEndpoints.systemInfo()
      .then(response => setSystemInfo(response.data))
      .catch(console.error);
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!input.trim() || isLoading) return;

    const userMessage = {
      content: input,
      type: 'user',
      timestamp: new Date(),
    };

    setMessages(prev => [...prev, userMessage]);
    setInput('');
    setIsLoading(true);

    try {
      const response = await apiEndpoints.chat({
        query: input,
        use_reranking: true,
        top_k: 3,
      });

      const assistantMessage = {
        content: response.data.answer,
        type: 'assistant',
        timestamp: new Date(),
        sources: response.data.sources,
        metadata: response.data.metadata,
        processingTime: response.data.processing_time,
      };

      setMessages(prev => [...prev, assistantMessage]);
    } catch (error) {
      const errorMessage = {
        content: `Error: ${error.message}`,
        type: 'assistant',
        timestamp: new Date(),
        isError: true,
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  const getToolIcon = (tool) => {
    switch (tool) {
      case 'web': return <Globe className="w-4 h-4" />;
      case 'pdf': return <FileText className="w-4 h-4" />;
      case 'arxiv': return <Brain className="w-4 h-4" />;
      default: return <Search className="w-4 h-4" />;
    }
  };

  return (
    <div className="flex h-screen bg-gray-50">
      {/* Sidebar */}
      <div className="w-64 bg-white border-r border-gray-200 p-4 flex flex-col">
        <div className="flex items-center gap-2 mb-6">
          <Brain className="w-6 h-6 text-primary-600" />
          <h1 className="text-lg font-bold text-gray-900">Advanced RAG</h1>
        </div>

        <div className="space-y-2 flex-1">
          <button
            onClick={() => setShowUpload(!showUpload)}
            className="w-full flex items-center gap-3 px-3 py-2 text-left rounded-lg hover:bg-gray-100 transition-colors"
          >
            <Upload className="w-4 h-4" />
            <span>Upload Document</span>
          </button>

          <button
            onClick={() => setShowInfo(!showInfo)}
            className="w-full flex items-center gap-3 px-3 py-2 text-left rounded-lg hover:bg-gray-100 transition-colors"
          >
            <Info className="w-4 h-4" />
            <span>System Info</span>
          </button>
        </div>

        {systemInfo && (
          <div className="border-t border-gray-200 pt-4 mt-4">
            <h3 className="text-sm font-medium text-gray-700 mb-2">Features</h3>
            <div className="space-y-1 text-xs text-gray-600">
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                Multi-Vector Indexing
              </div>
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                Contextual Retrieval
              </div>
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                Speculative Reranking
              </div>
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                Agentic Routing
              </div>
              {systemInfo.features.web_scraping && (
                <div className="flex items-center gap-2">
                  <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                  Web Scraping
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Main Chat Area */}
      <div className="flex-1 flex flex-col">
        {/* Header */}
        <div className="bg-white border-b border-gray-200 px-6 py-4">
          <div className="flex items-center justify-between">
            <h2 className="text-xl font-semibold text-gray-900">Chat Interface</h2>
            <div className="flex items-center gap-2 text-sm text-gray-600">
              {systemInfo && (
                <>
                  <span>Model: {systemInfo.models.llm.model_name.split('/')[-1]}</span>
                  <span>•</span>
                  <span>Quantization: {systemInfo.models.llm.quantization}</span>
                </>
              )}
            </div>
          </div>
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto px-6 py-4 space-y-4">
          {messages.length === 0 ? (
            <div className="text-center py-12">
              <Brain className="w-12 h-12 text-primary-600 mx-auto mb-4" />
              <h3 className="text-lg font-medium text-gray-900 mb-2">
                Welcome to Advanced RAG System
              </h3>
              <p className="text-gray-600 max-w-md mx-auto">
                Ask questions about your documents, upload PDFs, or request web scraping. 
                The system uses multi-vector indexing and intelligent routing for accurate responses.
              </p>
            </div>
          ) : (
            messages.map((message, index) => (
              <ChatMessage
                key={index}
                message={message}
                getToolIcon={getToolIcon}
              />
            ))
          )}
          
          {isLoading && (
            <div className="flex items-start gap-3 mr-auto max-w-[80%]">
              <div className="w-8 h-8 bg-primary-100 rounded-full flex items-center justify-center">
                <Brain className="w-4 h-4 text-primary-600" />
              </div>
              <div className="bg-white border border-gray-200 rounded-lg px-4 py-3 shadow-sm">
                <div className="loading-dots text-gray-600">Thinking</div>
              </div>
            </div>
          )}
          
          <div ref={messagesEndRef} />
        </div>

        {/* Input */}
        <div className="bg-white border-t border-gray-200 px-6 py-4">
          <form onSubmit={handleSubmit} className="flex gap-3">
            <button
              type="button"
              onClick={() => setShowUpload(true)}
              className="p-2 text-gray-500 hover:text-primary-600 transition-colors"
              title="Upload document"
            >
              <Paperclip className="w-5 h-5" />
            </button>
            
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyPress={handleKeyPress}
              placeholder="Ask a question or provide a URL to scrape..."
              className="flex-1 px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-primary-500 focus:border-transparent"
              disabled={isLoading}
            />
            
            <button
              type="submit"
              disabled={!input.trim() || isLoading}
              className="px-4 py-2 bg-primary-600 text-white rounded-lg hover:bg-primary-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors flex items-center gap-2"
            >
              <Send className="w-4 h-4" />
              Send
            </button>
          </form>
        </div>
      </div>

      {/* Modals */}
      {showUpload && (
        <DocumentUpload
          onClose={() => setShowUpload(false)}
          onSuccess={() => {
            setShowUpload(false);
            // Could add a success message here
          }}
        />
      )}

      {showInfo && (
        <SystemInfo
          info={systemInfo}
          onClose={() => setShowInfo(false)}
        />
      )}
    </div>
  );
};

export default ChatInterface;
