import axios from 'axios'
import { AlertCircle, Check, CheckCircle2, FileText, LoaderCircle, Plus, Upload, X } from 'lucide-react'
import { useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { getKnowledgeBase, uploadDocuments, type DocumentResponse, type KnowledgeBaseResponse } from '@/lib/api'

type FileStatus = 'queued' | 'uploading' | 'completed' | 'failed'

interface UploadItem {
  id: string
  file: File
  status: FileStatus
  progress: number
  result?: DocumentResponse
  error?: string
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function errorMessage(error: unknown): string {
  if (axios.isAxiosError<{ error?: { message?: string } }>(error)) {
    return error.response?.data.error?.message ?? 'Could not reach the document service. Check that the backend is running.'
  }
  return 'An unexpected upload error occurred.'
}

function documentStatus(item: UploadItem) {
  if (item.status === 'uploading') return 'Uploading'
  if (item.status === 'completed') return item.result?.duplicate ? 'Already indexed' : 'Indexed'
  if (item.status === 'failed') return 'Failed'
  return 'Ready'
}

export function NewBuild() {
  const inputRef = useRef<HTMLInputElement>(null)
  const [items, setItems] = useState<UploadItem[]>([])
  const [knowledgeBase, setKnowledgeBase] = useState<KnowledgeBaseResponse | null>(null)
  const [knowledgeBaseId, setKnowledgeBaseId] = useState<string | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [requestError, setRequestError] = useState<string | null>(null)

  const addFiles = (selectedFiles: FileList | File[]) => {
    const newItems = Array.from(selectedFiles).map((file) => ({
      id: crypto.randomUUID(),
      file,
      status: 'queued' as const,
      progress: 0,
    }))
    setItems((current) => [...current, ...newItems])
    setRequestError(null)
  }

  const handleUpload = async () => {
    const pending = items.filter((item) => item.status === 'queued' || item.status === 'failed')
    if (!pending.length || isUploading) return

    setIsUploading(true)
    setRequestError(null)
    setItems((current) =>
      current.map((item) => pending.some((candidate) => candidate.id === item.id)
        ? { ...item, status: 'uploading', progress: 0, error: undefined }
        : item),
    )

    try {
      const response = await uploadDocuments(
        pending.map((item) => item.file),
        knowledgeBaseId,
        (progressEvent) => {
          const progress = progressEvent.total
            ? Math.round((progressEvent.loaded / progressEvent.total) * 100)
            : 0
          setItems((current) => current.map((item) =>
            pending.some((candidate) => candidate.id === item.id) && item.status === 'uploading'
              ? { ...item, progress }
              : item,
          ))
        },
      )

      setKnowledgeBaseId(response.knowledge_base_id)
      setItems((current) => current.map((item) => {
        const index = pending.findIndex((candidate) => candidate.id === item.id)
        if (index < 0) return item
        const document = response.documents[index]
        if (!document) return { ...item, status: 'failed', error: 'The server did not return this file result.' }
        return {
          ...item,
          status: document.processing_status === 'completed' ? 'completed' : 'failed',
          progress: 100,
          result: document,
          error: document.error_message ?? undefined,
        }
      }))
      setKnowledgeBase(await getKnowledgeBase(response.knowledge_base_id))
    } catch (error) {
      setRequestError(errorMessage(error))
      setItems((current) => current.map((item) =>
        pending.some((candidate) => candidate.id === item.id) && item.status === 'uploading'
          ? { ...item, status: 'failed', error: errorMessage(error) }
          : item,
      ))
    } finally {
      setIsUploading(false)
    }
  }

  const startFresh = () => {
    setKnowledgeBase(null)
    setKnowledgeBaseId(null)
    setItems([])
    setRequestError(null)
  }

  return (
    <div className="page-enter">
      <div className="eyebrow"><span className="eyebrow-line" /> WORKSPACE / KNOWLEDGE</div>
      <div className="mt-3 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="page-title">New Build</h1>
          <p className="mt-2 max-w-xl text-sm leading-6 text-zinc-500">Start by adding source documents to your knowledge base. ForgeAI parses and indexes them for retrieval.</p>
        </div>
        {knowledgeBaseId && (
          <Button variant="outline" size="sm" onClick={startFresh}><Plus size={14} />New knowledge base</Button>
        )}
      </div>

      {knowledgeBase && (
        <section className="surface-card mt-7 flex flex-wrap items-center justify-between gap-4 px-5 py-4">
          <div className="min-w-0">
            <div className="text-[10px] font-medium uppercase tracking-[0.13em] text-zinc-500">Current knowledge base</div>
            <div className="mt-1 truncate text-sm font-medium text-zinc-200">{knowledgeBase.name}</div>
            <div className="mt-1 break-all font-mono text-[10px] text-zinc-600">{knowledgeBase.knowledge_base_id}</div>
          </div>
          <div className="flex gap-5">
            <div><div className="font-mono text-lg text-zinc-200">{knowledgeBase.document_count}</div><div className="text-[10px] text-zinc-500">Documents</div></div>
            <div><div className="font-mono text-lg text-zinc-200">{knowledgeBase.chunk_count}</div><div className="text-[10px] text-zinc-500">Chunks</div></div>
          </div>
        </section>
      )}

      <section className="mt-7">
        <div className="mb-3 flex items-center justify-between">
          <div><h2 className="text-sm font-medium text-zinc-200">Source documents</h2><p className="mt-1 text-xs text-zinc-600">PDF, DOCX, TXT, or CSV · processed by the ForgeAI API</p></div>
        </div>
        <button
          type="button"
          className={`upload-dropzone ${isDragging ? 'upload-dropzone-active' : ''}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(event) => { event.preventDefault(); setIsDragging(true) }}
          onDragLeave={(event) => { event.preventDefault(); setIsDragging(false) }}
          onDrop={(event) => { event.preventDefault(); setIsDragging(false); addFiles(event.dataTransfer.files) }}
          disabled={isUploading}
        >
          <span className="upload-drop-icon"><Upload size={19} /></span>
          <span className="mt-3 text-sm font-medium text-zinc-200">Drop files to add them to your knowledge base</span>
          <span className="mt-1.5 text-xs text-zinc-500">or <span className="text-violet-300">browse files</span> · maximum size configured by the server</span>
          <span className="mt-4 flex flex-wrap justify-center gap-2">
            {['PDF', 'DOCX', 'TXT', 'CSV'].map((type) => <span className="file-type-pill" key={type}>{type}</span>)}
          </span>
        </button>
        <input
          ref={inputRef}
          type="file"
          className="sr-only"
          accept=".pdf,.docx,.txt,.csv"
          multiple
          onChange={(event) => { if (event.target.files) addFiles(event.target.files); event.target.value = '' }}
        />
      </section>

      {requestError && (
        <div className="upload-request-error mt-4"><AlertCircle size={16} /><span>{requestError}</span></div>
      )}

      <section className="mt-5">
        {items.length > 0 && (
          <div className="surface-card overflow-hidden">
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <span className="text-xs font-medium text-zinc-300">Selected files</span>
              <button type="button" className="text-[11px] text-zinc-500 hover:text-zinc-300" disabled={isUploading} onClick={() => setItems([])}>Clear</button>
            </div>
            <ul className="divide-y divide-line">
              {items.map((item) => (
                <li className="flex items-center gap-3 px-4 py-3" key={item.id}>
                  <span className="small-empty-icon h-9 w-9 shrink-0"><FileText size={16} /></span>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                      <span className="truncate text-xs font-medium text-zinc-300">{item.file.name}</span>
                      <span className="text-[10px] text-zinc-600">{formatBytes(item.file.size)}</span>
                    </div>
                    {item.status === 'uploading' && (
                      <div className="mt-2 h-1 overflow-hidden rounded-full bg-white/[0.07]">
                        <div className="h-full rounded-full bg-violet transition-all" style={{ width: `${item.progress}%` }} />
                      </div>
                    )}
                    {item.error && <p className="mt-1 text-[10px] text-red-300">{item.error}</p>}
                    {item.result?.chunk_count !== undefined && item.status === 'completed' && (
                      <p className="mt-1 text-[10px] text-zinc-500">{item.result.chunk_count} chunks{item.result.duplicate ? ' · existing indexed document' : ''}</p>
                    )}
                  </div>
                  <div className={`upload-status upload-status-${item.status}`}>
                    {item.status === 'uploading' && <LoaderCircle size={13} className="animate-spin" />}
                    {item.status === 'completed' && <CheckCircle2 size={13} />}
                    {item.status === 'failed' && <AlertCircle size={13} />}
                    {item.status === 'queued' && <Check size={13} />}
                    <span className="hidden sm:inline">{documentStatus(item)}</span>
                  </div>
                  {!isUploading && item.status !== 'uploading' && (
                    <button type="button" aria-label={`Remove ${item.file.name}`} className="icon-button h-7 w-7" onClick={() => setItems((current) => current.filter((entry) => entry.id !== item.id))}>
                      <X size={14} />
                    </button>
                  )}
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>

      <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
        <p className="text-[11px] text-zinc-600">
          {knowledgeBase ? 'Files are stored in this knowledge base.' : 'A knowledge base will be created when you upload your first file.'}
        </p>
        <Button onClick={handleUpload} disabled={isUploading || !items.some((item) => item.status === 'queued' || item.status === 'failed')}>
          {isUploading ? <LoaderCircle size={15} className="animate-spin" /> : <Upload size={15} />}
          {isUploading ? 'Processing documents…' : 'Upload and index'}
        </Button>
      </div>
    </div>
  )
}
