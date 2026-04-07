import React from 'react';
import ReactMarkdown from 'react-markdown';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { tomorrow } from 'react-syntax-highlighter/dist/cjs/styles/prism';
import { formatDistanceToNow } from 'date-fns';
import { Brain, User, Clock, FileText, ExternalLink, CheckCircle, AlertCircle } from 'lucide-react';

const ChatMessage = ({ message, getToolIcon }) => {
  const isUser = message.type === 'user';
  const isError = message.isError;

  const formatTime = (timestamp) => {
    return formatDistanceToNow(new Date(timestamp), { addSuffix: true });
  };

  const renderSources = () => {
    if (!message.sources || message.sources.length === 0) return null;

    return (
      <div className="mt-3 space-y-2">
        <h4 className="text-sm font-medium text-gray-700 flex items-center gap-2">
          <FileText className="w-4 h-4" />
          Sources ({message.sources.length})
        </h4>
        <div className="space-y-1">
          {message.sources.map((source, index) => (
            <div
              key={index}
              className="text-xs bg-gray-50 rounded p-2 border border-gray-200"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex-1">
                  <div className="font-medium text-gray-800 truncate">
                    {source.metadata.title || 'Untitled Document'}
                  </div>
                  <div className="text-gray-600 mt-1 line-clamp-2">
                    {source.content.substring(0, 150)}...
                  </div>
                  <div className="flex items-center gap-2 mt-1 text-gray-500">
                    <span>Type: {source.metadata.doc_type}</span>
                    <span>•</span>
                    <span>Score: {source.score.toFixed(3)}</span>
                    {source.vector_type && (
                      <>
                        <span>•</span>
                        <span>Vector: {source.vector_type}</span>
                      </>
                    )}
                  </div>
                </div>
                {source.metadata.url && (
                  <a
                    href={source.metadata.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary-600 hover:text-primary-800"
                  >
                    <ExternalLink className="w-3 h-3" />
                  </a>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    );
  };

  const renderMetadata = () => {
    if (!message.metadata) return null;

    const { tool_used, routing_confidence, reranking_used, sources_count } = message.metadata;

    return (
      <div className="mt-2 flex items-center gap-3 text-xs text-gray-500">
        {tool_used && (
          <div className="flex items-center gap-1">
            {getToolIcon(tool_used)}
            <span>Tool: {tool_used}</span>
          </div>
        )}
        {routing_confidence && (
          <div className="flex items-center gap-1">
            <span>Confidence: {(routing_confidence * 100).toFixed(0)}%</span>
          </div>
        )}
        {reranking_used && (
          <div className="flex items-center gap-1">
            <CheckCircle className="w-3 h-3 text-green-500" />
            <span>Reranked</span>
          </div>
        )}
        {message.processingTime && (
          <div className="flex items-center gap-1">
            <Clock className="w-3 h-3" />
            <span>{message.processingTime.toFixed(2)}s</span>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className={`flex items-start gap-3 ${isUser ? 'ml-auto justify-end' : 'mr-auto'}`}>
      {/* Avatar */}
      <div
        className={`w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0 ${
          isUser
            ? 'bg-primary-600 text-white'
            : isError
            ? 'bg-red-100 text-red-600'
            : 'bg-primary-100 text-primary-600'
        }`}
      >
        {isUser ? (
          <User className="w-4 h-4" />
        ) : isError ? (
          <AlertCircle className="w-4 h-4" />
        ) : (
          <Brain className="w-4 h-4" />
        )}
      </div>

      {/* Message Content */}
      <div
        className={`max-w-[80%] rounded-lg px-4 py-3 ${
          isUser
            ? 'bg-primary-100 text-primary-900'
            : isError
            ? 'bg-red-50 text-red-900 border border-red-200'
            : 'bg-white border border-gray-200 shadow-sm'
        }`}
      >
        {/* Message Text */}
        <div className="prose prose-sm max-w-none">
          {isUser ? (
            <p className="whitespace-pre-wrap">{message.content}</p>
          ) : (
            <ReactMarkdown
              components={{
                code({ node, inline, className, children, ...props }) {
                  const match = /language-(\w+)/.exec(className || '');
                  return !inline && match ? (
                    <SyntaxHighlighter
                      style={tomorrow}
                      language={match[1]}
                      PreTag="div"
                      {...props}
                    >
                      {String(children).replace(/\n$/, '')}
                    </SyntaxHighlighter>
                  ) : (
                    <code className={className} {...props}>
                      {children}
                    </code>
                  );
                },
                a: ({ href, children }) => (
                  <a
                    href={href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary-600 hover:text-primary-800 underline"
                  >
                    {children}
                  </a>
                ),
                ul: ({ children }) => (
                  <ul className="list-disc list-inside my-2 space-y-1">{children}</ul>
                ),
                ol: ({ children }) => (
                  <ol className="list-decimal list-inside my-2 space-y-1">{children}</ol>
                ),
                li: ({ children }) => (
                  <li className="my-1">{children}</li>
                ),
              }}
            >
              {message.content}
            </ReactMarkdown>
          )}
        </div>

        {/* Sources */}
        {!isUser && renderSources()}

        {/* Metadata */}
        {!isUser && renderMetadata()}

        {/* Timestamp */}
        <div className={`mt-2 text-xs ${isUser ? 'text-primary-700' : 'text-gray-500'}`}>
          {formatTime(message.timestamp)}
        </div>
      </div>
    </div>
  );
};

export default ChatMessage;
