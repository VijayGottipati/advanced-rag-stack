import React, { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { X, Upload, FileText, CheckCircle, AlertCircle, Loader2 } from 'lucide-react';
import { apiEndpoints } from '../utils/api';
import toast from 'react-hot-toast';

const DocumentUpload = ({ onClose, onSuccess }) => {
  const [uploadProgress, setUploadProgress] = useState({
    isUploading: false,
    fileName: '',
    status: '',
    error: null,
  });

  const onDrop = useCallback(async (acceptedFiles) => {
    const file = acceptedFiles[0];
    if (!file) return;

    // Validate file type
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      toast.error('Only PDF files are supported');
      return;
    }

    // Validate file size (50MB)
    if (file.size > 50 * 1024 * 1024) {
      toast.error('File size must be less than 50MB');
      return;
    }

    setUploadProgress({
      isUploading: true,
      fileName: file.name,
      status: 'Uploading and processing...',
      error: null,
    });

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await apiEndpoints.uploadDocument(formData, file.name);

      setUploadProgress({
        isUploading: false,
        fileName: file.name,
        status: 'Document uploaded successfully!',
        error: null,
      });

      toast.success('Document uploaded and is being processed');
      
      // Auto-close after success
      setTimeout(() => {
        onSuccess();
      }, 2000);

    } catch (error) {
      setUploadProgress({
        isUploading: false,
        fileName: file.name,
        status: '',
        error: error.message,
      });

      toast.error(`Upload failed: ${error.message}`);
    }
  }, [onSuccess]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'application/pdf': ['.pdf'],
    },
    multiple: false,
    disabled: uploadProgress.isUploading,
  });

  return (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50">
      <div className="bg-white rounded-xl shadow-xl w-full max-w-md mx-4">
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b border-gray-200">
          <h3 className="text-lg font-semibold text-gray-900">Upload Document</h3>
          <button
            onClick={onClose}
            className="text-gray-400 hover:text-gray-600 transition-colors"
            disabled={uploadProgress.isUploading}
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content */}
        <div className="p-6">
          {!uploadProgress.isUploading && !uploadProgress.error && !uploadProgress.status ? (
            <div>
              {/* Drop Zone */}
              <div
                {...getRootProps()}
                className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-colors ${
                  isDragActive
                    ? 'border-primary-500 bg-primary-50'
                    : 'border-gray-300 hover:border-primary-400 hover:bg-gray-50'
                }`}
              >
                <input {...getInputProps()} />
                
                <div className="flex flex-col items-center space-y-3">
                  <div className={`p-3 rounded-full ${
                    isDragActive ? 'bg-primary-100' : 'bg-gray-100'
                  }`}>
                    {isDragActive ? (
                      <Upload className="w-6 h-6 text-primary-600" />
                    ) : (
                      <FileText className="w-6 h-6 text-gray-600" />
                    )}
                  </div>
                  
                  <div>
                    <p className="text-lg font-medium text-gray-900">
                      {isDragActive ? 'Drop your PDF here' : 'Upload PDF Document'}
                    </p>
                    <p className="text-sm text-gray-600 mt-1">
                      Drag and drop or click to browse
                    </p>
                  </div>
                  
                  <div className="text-xs text-gray-500 space-y-1">
                    <p>PDF files only</p>
                    <p>Maximum file size: 50MB</p>
                    <p>Documents will be processed automatically</p>
                  </div>
                </div>
              </div>

              {/* Features Info */}
              <div className="mt-6 p-4 bg-blue-50 rounded-lg">
                <h4 className="text-sm font-medium text-blue-900 mb-2">Advanced Processing</h4>
                <ul className="text-xs text-blue-800 space-y-1">
                  <li>• Multi-vector indexing (text, tables, images)</li>
                  <li>• Contextual chunking for better retrieval</li>
                  <li>• Automatic table and figure extraction</li>
                  <li>• Semantic search capabilities</li>
                </ul>
              </div>
            </div>
          ) : (
            // Upload Progress/Status
            <div className="text-center py-8">
              {uploadProgress.isUploading ? (
                <div className="space-y-4">
                  <div className="flex justify-center">
                    <Loader2 className="w-8 h-8 text-primary-600 animate-spin" />
                  </div>
                  <div>
                    <p className="text-lg font-medium text-gray-900">
                      Processing Document
                    </p>
                    <p className="text-sm text-gray-600 mt-1">
                      {uploadProgress.fileName}
                    </p>
                    <p className="text-xs text-gray-500 mt-2">
                      {uploadProgress.status}
                    </p>
                  </div>
                </div>
              ) : uploadProgress.error ? (
                <div className="space-y-4">
                  <div className="flex justify-center">
                    <AlertCircle className="w-8 h-8 text-red-600" />
                  </div>
                  <div>
                    <p className="text-lg font-medium text-red-900">
                      Upload Failed
                    </p>
                    <p className="text-sm text-red-600 mt-1">
                      {uploadProgress.fileName}
                    </p>
                    <p className="text-xs text-red-500 mt-2">
                      {uploadProgress.error}
                    </p>
                  </div>
                  <button
                    onClick={() => setUploadProgress({ isUploading: false, fileName: '', status: '', error: null })}
                    className="px-4 py-2 bg-red-600 text-white rounded-lg hover:bg-red-700 transition-colors"
                  >
                    Try Again
                  </button>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="flex justify-center">
                    <CheckCircle className="w-8 h-8 text-green-600" />
                  </div>
                  <div>
                    <p className="text-lg font-medium text-green-900">
                      Upload Successful
                    </p>
                    <p className="text-sm text-green-600 mt-1">
                      {uploadProgress.fileName}
                    </p>
                    <p className="text-xs text-green-500 mt-2">
                      {uploadProgress.status}
                    </p>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default DocumentUpload;
