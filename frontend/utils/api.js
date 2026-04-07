import axios from 'axios';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor for logging
api.interceptors.request.use(
  (request) => {
    console.log('Starting Request', JSON.stringify(request, null, 2));
    return request;
  },
  (error) => {
    console.error('Request Error', error);
    return Promise.reject(error);
  }
);

// Response interceptor for error handling
api.interceptors.response.use(
  (response) => {
    return response;
  },
  (error) => {
    console.error('Response Error', error.response?.data || error);
    const message = error.response?.data?.detail || error.message || 'An error occurred';
    return Promise.reject(new Error(message));
  }
);

export const apiEndpoints = {
  // Health and system info
  health: () => api.get('/'),
  systemInfo: () => api.get('/info'),
  
  // Chat and RAG
  chat: (data) => api.post('/api/v1/chat', data),
  search: (data) => api.post('/api/v1/search', data),
  
  // Document management
  uploadDocument: (formData, title) => 
    api.post('/api/v1/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      params: { title }
    }),
  
  // Collections
  listCollections: () => api.get('/api/v1/collections'),
  deleteCollection: (name) => api.delete(`/api/v1/collections/${name}`),
};

export default api;
