import axios, { type AxiosProgressEvent } from 'axios'

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api',
  timeout: 5000,
  headers: { Accept: 'application/json' },
})

export interface HealthResponse {
  status: string
}

export interface DocumentResponse {
  document_id: string
  knowledge_base_id: string
  document_name: string
  file_hash: string
  file_type: string
  processing_status: 'processing' | 'completed' | 'failed'
  chunk_count: number
  error_code: string | null
  error_message: string | null
  created_at: string
  updated_at: string
  duplicate: boolean
}

export interface UploadResponse {
  knowledge_base_id: string
  documents: DocumentResponse[]
  succeeded_count: number
  failed_count: number
}

export interface KnowledgeBaseResponse {
  knowledge_base_id: string
  name: string
  created_at: string
  document_count: number
  chunk_count: number
  documents: DocumentResponse[]
}

export async function getHealth(): Promise<HealthResponse> {
  const response = await api.get<HealthResponse>('/health')
  return response.data
}

export async function uploadDocuments(
  files: File[],
  knowledgeBaseId: string | null,
  onProgress: (progress: AxiosProgressEvent) => void,
): Promise<UploadResponse> {
  const formData = new FormData()
  files.forEach((file) => formData.append('files', file))
  if (knowledgeBaseId) formData.append('knowledge_base_id', knowledgeBaseId)

  const response = await api.post<UploadResponse>('/documents/upload', formData, {
    onUploadProgress: onProgress,
  })
  return response.data
}

export async function getKnowledgeBase(knowledgeBaseId: string): Promise<KnowledgeBaseResponse> {
  const response = await api.get<KnowledgeBaseResponse>(`/documents/knowledge-bases/${knowledgeBaseId}`)
  return response.data
}
