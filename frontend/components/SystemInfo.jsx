import React from 'react';
import { X, Cpu, Database, Globe, Brain, Zap, Settings, CheckCircle } from 'lucide-react';

const SystemInfo = ({ info, onClose }) => {
  if (!info) return null;

  const features = info.features || {};
  const models = info.models || {};
  const configuration = info.configuration || {};

  return (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50">
      <div className="bg-white rounded-xl shadow-xl w-full max-w-2xl mx-4 max-h-[80vh] overflow-y-auto">
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b border-gray-200 sticky top-0 bg-white">
          <h3 className="text-lg font-semibold text-gray-900">System Information</h3>
          <button
            onClick={onClose}
            className="text-gray-400 hover:text-gray-600 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content */}
        <div className="p-6 space-y-6">
          {/* System Overview */}
          <div>
            <h4 className="text-md font-medium text-gray-900 mb-3 flex items-center gap-2">
              <Cpu className="w-5 h-5 text-primary-600" />
              System Overview
            </h4>
            <div className="bg-gray-50 rounded-lg p-4">
              <div className="grid grid-cols-2 gap-4 text-sm">
                <div>
                  <span className="text-gray-600">Name:</span>
                  <span className="ml-2 text-gray-900">{info.system?.name}</span>
                </div>
                <div>
                  <span className="text-gray-600">Version:</span>
                  <span className="ml-2 text-gray-900">{info.system?.version}</span>
                </div>
                <div>
                  <span className="text-gray-600">Environment:</span>
                  <span className="ml-2 text-gray-900">{info.system?.environment}</span>
                </div>
              </div>
            </div>
          </div>

          {/* Models */}
          <div>
            <h4 className="text-md font-medium text-gray-900 mb-3 flex items-center gap-2">
              <Brain className="w-5 h-5 text-primary-600" />
              AI Models
            </h4>
            <div className="space-y-3">
              {/* LLM */}
              <div className="bg-gray-50 rounded-lg p-4">
                <div className="flex items-center justify-between mb-2">
                  <span className="font-medium text-gray-900">Language Model</span>
                  <span className="text-xs bg-green-100 text-green-800 px-2 py-1 rounded-full">
                    {models.llm?.gpu_available ? 'GPU' : 'CPU'}
                  </span>
                </div>
                <div className="text-sm text-gray-600 space-y-1">
                  <div>Model: {models.llm?.model_name?.split('/')?.pop()}</div>
                  <div>Quantization: {models.llm?.quantization}</div>
                  <div>Max Context: {models.llm?.max_model_len} tokens</div>
                </div>
              </div>

              {/* Embedding Model */}
              <div className="bg-gray-50 rounded-lg p-4">
                <div className="font-medium text-gray-900 mb-2">Embedding Model</div>
                <div className="text-sm text-gray-600">
                  {models.embedding?.split('/')?.pop()}
                </div>
              </div>

              {/* Reranker */}
              <div className="bg-gray-50 rounded-lg p-4">
                <div className="font-medium text-gray-900 mb-2">Reranker Model</div>
                <div className="text-sm text-gray-600">
                  {models.reranker?.split('/')?.pop()}
                </div>
              </div>
            </div>
          </div>

          {/* Features */}
          <div>
            <h4 className="text-md font-medium text-gray-900 mb-3 flex items-center gap-2">
              <Zap className="w-5 h-5 text-primary-600" />
              Advanced Features
            </h4>
            <div className="grid grid-cols-2 gap-3">
              {Object.entries(features).map(([feature, enabled]) => (
                <div
                  key={feature}
                  className={`flex items-center gap-2 p-3 rounded-lg border ${
                    enabled
                      ? 'bg-green-50 border-green-200'
                      : 'bg-gray-50 border-gray-200'
                  }`}
                >
                  <CheckCircle
                    className={`w-4 h-4 ${
                      enabled ? 'text-green-600' : 'text-gray-400'
                    }`}
                  />
                  <span className={`text-sm capitalize ${
                    enabled ? 'text-green-900' : 'text-gray-600'
                  }`}>
                    {feature.replace('_', ' ')}
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* Configuration */}
          <div>
            <h4 className="text-md font-medium text-gray-900 mb-3 flex items-center gap-2">
              <Settings className="w-5 h-5 text-primary-600" />
              Configuration
            </h4>
            <div className="bg-gray-50 rounded-lg p-4">
              <div className="grid grid-cols-2 gap-4 text-sm">
                <div>
                  <span className="text-gray-600">Chunk Size:</span>
                  <span className="ml-2 text-gray-900">{configuration.chunk_size} tokens</span>
                </div>
                <div>
                  <span className="text-gray-600">Retrieval Top-K:</span>
                  <span className="ml-2 text-gray-900">{configuration.top_k_retrieval}</span>
                </div>
                <div>
                  <span className="text-gray-600">Rerank Top-K:</span>
                  <span className="ml-2 text-gray-900">{configuration.top_k_rerank}</span>
                </div>
                <div>
                  <span className="text-gray-600">Max File Size:</span>
                  <span className="ml-2 text-gray-900">
                    {(configuration.max_file_size / 1024 / 1024).toFixed(0)}MB
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* Performance Notes */}
          <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
            <h4 className="text-sm font-medium text-blue-900 mb-2 flex items-center gap-2">
              <Database className="w-4 h-4" />
              Performance Features
            </h4>
            <ul className="text-xs text-blue-800 space-y-1">
              <li>• PagedAttention for efficient memory management</li>
              <li>• Continuous batching for higher throughput</li>
              <li>• Scalar quantization for memory optimization</li>
              <li>• Multi-vector indexing for different content types</li>
              <li>• Speculative reranking for improved accuracy</li>
              <li>• Agentic routing for intelligent tool selection</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};

export default SystemInfo;
