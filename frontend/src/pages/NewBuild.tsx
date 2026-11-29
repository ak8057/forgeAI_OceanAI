import axios from 'axios'
import {
  AlertCircle,
  Check,
  CheckCircle2,
  ChevronDown,
  FileText,
  LoaderCircle,
  MessageSquareText,
  Plus,
  Save,
  Sparkles,
  Upload,
  X,
  ShieldCheck,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import {
  answerIntake,
  approveAgentDefinition,
  evaluateGroundability,
  finalizeIntake,
  generateAgentDefinition,
  generateEvaluationSet,
  getAgentDefinition,
  getEvaluationSet,
  getGroundability,
  getIntakeSession,
  getKnowledgeBase,
  getLLMProviderInfo,
  listKnowledgeBases,
  listAgentDefinitions,
  listEvaluationSets,
  startIntake,
  uploadDocuments,
  type DocumentResponse,
  type AgentDefinition,
  type EvaluationSet,
  type IntakeSession,
  type GroundabilityEvaluation,
  type GroundabilityRequirementResult,
  type KnowledgeBaseListItem,
  type KnowledgeBaseResponse,
  type LLMProviderInfo,
  type RequirementsDocument,
} from '@/lib/api'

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
  if (axios.isAxiosError<{ error?: { message?: string; evaluation_set_id?: string }; detail?: string | { message?: string } }>(error)) {
    const detail = error.response?.data.detail
    return error.response?.data.error?.message
      ?? (typeof detail === 'string' ? detail : detail?.message)
      ?? 'Could not reach the ForgeAI API. Check that the backend is running.'
  }
  return error instanceof Error ? error.message : 'An unexpected error occurred.'
}

function classificationStyle(classification: GroundabilityRequirementResult['classification']): string {
  if (classification === 'DOCUMENT_SUPPORTED' || classification === 'TOOL_SUPPORTED' || classification === 'DOCUMENT_AND_TOOL_SUPPORTED') {
    return 'border-emerald-400/20 bg-emerald-400/[0.05] text-emerald-200'
  }
  if (classification === 'IMPLEMENTABLE') return 'border-cyan-400/20 bg-cyan-400/[0.05] text-cyan-200'
  if (classification === 'NOT_IMPLEMENTED') return 'border-red-400/20 bg-red-400/[0.05] text-red-200'
  if (classification === 'UNCONFIGURED_DEPENDENCY') return 'border-amber-400/20 bg-amber-400/[0.05] text-amber-200'
  if (classification === 'NEEDS_CLARIFICATION') return 'border-violet/25 bg-violet/[0.06] text-violet-200'
  return 'border-red-400/20 bg-red-400/[0.05] text-red-200'
}

function documentStatus(item: UploadItem): string {
  if (item.status === 'uploading') return 'Uploading'
  if (item.status === 'completed') return item.result?.duplicate ? 'Already indexed' : 'Indexed'
  if (item.status === 'failed') return 'Failed'
  return 'Ready'
}

function Step({ number, title, active, complete }: {
  number: number
  title: string
  active: boolean
  complete: boolean
}) {
  return (
    <div className={`flex items-center gap-2 text-xs ${active ? 'text-violet-200' : complete ? 'text-zinc-300' : 'text-zinc-600'}`}>
      <span className={`grid h-6 w-6 place-items-center rounded-full border ${active ? 'border-violet/60 bg-violet/10' : complete ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300' : 'border-line'}`}>
        {complete ? <Check size={12} /> : number}
      </span>
      <span>{title}</span>
    </div>
  )
}

export function NewBuild() {
  const inputRef = useRef<HTMLInputElement>(null)
  const [items, setItems] = useState<UploadItem[]>([])
  const [knowledgeBases, setKnowledgeBases] = useState<KnowledgeBaseListItem[]>([])
  const [knowledgeBase, setKnowledgeBase] = useState<KnowledgeBaseResponse | null>(null)
  const [knowledgeBaseId, setKnowledgeBaseId] = useState<string | null>(null)
  const [brief, setBrief] = useState('')
  const [session, setSession] = useState<IntakeSession | null>(null)
  const [providerInfo, setProviderInfo] = useState<LLMProviderInfo | null>(null)
  const [answer, setAnswer] = useState('')
  const [requirementsDraft, setRequirementsDraft] = useState('')
  const [requirementsError, setRequirementsError] = useState<string | null>(null)
  const [groundability, setGroundability] = useState<GroundabilityEvaluation | null>(null)
  const [groundabilityError, setGroundabilityError] = useState<string | null>(null)
  const [agentDefinition, setAgentDefinition] = useState<AgentDefinition | null>(null)
  const [agentError, setAgentError] = useState<string | null>(null)
  const [evaluationSet, setEvaluationSet] = useState<EvaluationSet | null>(null)
  const [evaluationError, setEvaluationError] = useState<string | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [isWorking, setIsWorking] = useState(false)
  const [requestError, setRequestError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    const savedSessionId = sessionStorage.getItem('forgeai-intake-session')
    void Promise.allSettled([listKnowledgeBases(), getLLMProviderInfo()]).then(async ([kbResult, providerResult]) => {
      if (!active) return
      const initializationErrors: string[] = []
      if (kbResult.status === 'fulfilled') setKnowledgeBases(kbResult.value)
      else initializationErrors.push(`Knowledge bases could not be loaded: ${errorMessage(kbResult.reason)}`)
      if (providerResult.status === 'fulfilled') setProviderInfo(providerResult.value)
      else initializationErrors.push(`LLM provider information could not be loaded: ${errorMessage(providerResult.reason)}`)
      if (savedSessionId) {
        try {
          const restored = await getIntakeSession(savedSessionId)
          if (!active) return
          setSession(restored)
          setBrief(restored.original_brief)
          setKnowledgeBaseId(restored.knowledge_base_id)
          setRequirementsDraft(restored.requirements ? JSON.stringify(restored.requirements, null, 2) : '')
          const selected = await getKnowledgeBase(restored.knowledge_base_id)
          if (active) setKnowledgeBase(selected)
          const savedAgentId = sessionStorage.getItem('forgeai-agent-id')
          const restoredAgent = savedAgentId
            ? await getAgentDefinition(savedAgentId)
            : (await listAgentDefinitions(restored.session_id))[0] ?? null
          if (active && restoredAgent?.source_session_id === restored.session_id) {
            setAgentDefinition(restoredAgent)
          }
        } catch (error) {
          initializationErrors.push(`Saved intake session could not be restored: ${errorMessage(error)}`)
        }
      }
      if (active && initializationErrors.length > 0) setRequestError(initializationErrors.join(' '))
    })
    return () => { active = false }
  }, [])

  useEffect(() => {
    if (session) sessionStorage.setItem('forgeai-intake-session', session.session_id)
  }, [session])

  useEffect(() => {
    if (agentDefinition) sessionStorage.setItem('forgeai-agent-id', agentDefinition.agent_id)
  }, [agentDefinition])

  useEffect(() => {
    let active = true
    if (!agentDefinition) {
      setEvaluationSet(null)
      setEvaluationError(null)
      return () => { active = false }
    }
    void listEvaluationSets(agentDefinition.agent_id).then(async (sets) => {
      if (!active || sets.length === 0) return
      const restored = await getEvaluationSet(sets[0].evaluation_set_id)
      if (active) setEvaluationSet(restored)
    }).catch((error: unknown) => {
      if (active) setEvaluationError(errorMessage(error))
    })
    return () => { active = false }
  }, [agentDefinition?.agent_id])

  useEffect(() => {
    let active = true
    if (session?.status === 'COMPLETED' && session.requirements) {
      void getGroundability(session.session_id).then((result) => {
        if (active) setGroundability(result)
      }).catch((error: unknown) => {
        if (!active) return
        if (axios.isAxiosError(error) && error.response?.status === 404) return
        setGroundabilityError(errorMessage(error))
      })
    } else {
      setGroundability(null)
    }
    return () => { active = false }
  }, [session?.session_id, session?.status])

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

  const selectKnowledgeBase = async (id: string) => {
    setKnowledgeBaseId(id || null)
    setKnowledgeBase(null)
    if (!id) return
    try {
      const selected = await getKnowledgeBase(id)
      setKnowledgeBase(selected)
    } catch (error) {
      setRequestError(errorMessage(error))
    }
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
      try {
        const [nextKnowledgeBase, nextKnowledgeBases] = await Promise.all([
          getKnowledgeBase(response.knowledge_base_id),
          listKnowledgeBases(),
        ])
        setKnowledgeBase(nextKnowledgeBase)
        setKnowledgeBases(nextKnowledgeBases)
      } catch (error) {
        setRequestError(`Files were uploaded, but the knowledge-base summary could not be refreshed: ${errorMessage(error)}`)
      }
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

  const handleStartIntake = async () => {
    if (!knowledgeBaseId || brief.trim().length < 10 || isWorking) return
    setIsWorking(true)
    setRequestError(null)
    try {
      const created = await startIntake(brief.trim(), knowledgeBaseId)
      setSession(created)
      setAnswer('')
      setRequirementsDraft('')
    } catch (error) {
      setRequestError(errorMessage(error))
    } finally {
      setIsWorking(false)
    }
  }

  const handleAnswer = async (skip = false) => {
    if (!session || isWorking || (!skip && !answer.trim())) return
    setIsWorking(true)
    setRequestError(null)
    try {
      const updated = await answerIntake(session.session_id, skip ? null : answer.trim(), skip)
      setSession(updated)
      setAnswer('')
    } catch (error) {
      setRequestError(errorMessage(error))
    } finally {
      setIsWorking(false)
    }
  }

  const handleFinalize = async (saveDraft = false) => {
    if (!session || isWorking) return
    setIsWorking(true)
    setRequestError(null)
    setRequirementsError(null)
    try {
      let override: RequirementsDocument | undefined
      if (saveDraft) {
        try {
          override = JSON.parse(requirementsDraft) as RequirementsDocument
        } catch {
          setRequirementsError('Requirements must be valid JSON before they can be saved.')
          return
        }
      }
      const updated = await finalizeIntake(session.session_id, override)
      setSession(updated)
      setRequirementsDraft(updated.requirements ? JSON.stringify(updated.requirements, null, 2) : '')
      if (saveDraft) {
        setGroundability(null)
        setGroundabilityError(null)
        setAgentDefinition(null)
        setAgentError(null)
        setEvaluationSet(null)
        setEvaluationError(null)
        sessionStorage.removeItem('forgeai-agent-id')
      }
    } catch (error) {
      setRequestError(errorMessage(error))
    } finally {
      setIsWorking(false)
    }
  }

  const handleGroundability = async () => {
    if (!session || isWorking) return
    setIsWorking(true)
    setGroundabilityError(null)
    try {
      const result = await evaluateGroundability(session.session_id)
      setGroundability(result)
      setAgentDefinition(null)
      sessionStorage.removeItem('forgeai-agent-id')
    } catch (error) {
      setGroundabilityError(errorMessage(error))
      try {
        const persisted = await getGroundability(session.session_id)
        setGroundability(persisted)
      } catch {
        // The request error remains visible; there may not be a persisted evaluation yet.
      }
    } finally {
      setIsWorking(false)
    }
  }

  const handleGenerateAgent = async () => {
    if (!session || groundability?.status !== 'COMPLETED' || isWorking) return
    setIsWorking(true)
    setAgentError(null)
    try {
      const generated = await generateAgentDefinition(session.session_id)
      setAgentDefinition(generated)
    } catch (error) {
      setAgentError(errorMessage(error))
    } finally {
      setIsWorking(false)
    }
  }

  const handleApproveAgent = async () => {
    if (!agentDefinition || isWorking) return
    setIsWorking(true)
    setAgentError(null)
    try {
      setAgentDefinition(await approveAgentDefinition(agentDefinition.agent_id))
    } catch (error) {
      setAgentError(errorMessage(error))
    } finally {
      setIsWorking(false)
    }
  }

  const handleGenerateEvaluationSet = async () => {
    if (!agentDefinition || isWorking) return
    setIsWorking(true)
    setEvaluationError(null)
    try {
      setEvaluationSet(await generateEvaluationSet(agentDefinition.agent_id))
    } catch (error) {
      setEvaluationError(errorMessage(error))
      if (axios.isAxiosError<{ error?: { evaluation_set_id?: string } }>(error)) {
        const failedSetId = error.response?.data.error?.evaluation_set_id
        if (failedSetId) {
          try {
            setEvaluationSet(await getEvaluationSet(failedSetId))
          } catch (loadError) {
            setEvaluationError(`${errorMessage(error)} ${errorMessage(loadError)}`)
          }
        }
      }
    } finally {
      setIsWorking(false)
    }
  }

  const startFresh = () => {
    setSession(null)
    setBrief('')
    setAnswer('')
    setRequirementsDraft('')
    setGroundability(null)
    setGroundabilityError(null)
    setAgentDefinition(null)
    setAgentError(null)
    setRequestError(null)
    setRequirementsError(null)
    sessionStorage.removeItem('forgeai-intake-session')
    sessionStorage.removeItem('forgeai-agent-id')
  }

  const newKnowledgeBase = () => {
    setKnowledgeBase(null)
    setKnowledgeBaseId(null)
    setItems([])
    setRequestError(null)
  }

  const interviewComplete = session?.status === 'READY_TO_FINALIZE' || session?.status === 'COMPLETED'
  const activeStep = !session
    ? 1
    : session.status === 'COMPLETED'
      ? groundability?.status === 'COMPLETED'
        ? evaluationSet?.status === 'COMPLETED' ? 7 : agentDefinition ? 7 : 6
        : 5
      : interviewComplete ? 4 : 3

  return (
    <div className="page-enter">
      <div className="eyebrow"><span className="eyebrow-line" /> WORKSPACE / AGENT INTAKE</div>
      <div className="mt-3 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="page-title">New Build</h1>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-zinc-500">
            Define an agent, select its source knowledge, and review validated requirements before continuing.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {providerInfo && (
            <span className={`rounded-full border px-2.5 py-1 text-[10px] ${providerInfo.inference_mode === 'mock' ? 'border-amber-400/20 bg-amber-400/[0.06] text-amber-200' : 'border-cyan-400/20 bg-cyan-400/[0.06] text-cyan-200'}`}>
              {providerInfo.inference_mode === 'mock' ? 'MOCK MODE' : `${providerInfo.provider.toUpperCase()} · ${providerInfo.model}`}
              {!providerInfo.configured && ' · NOT CONFIGURED'}
            </span>
          )}
          {session && <Button variant="outline" size="sm" onClick={startFresh}><Plus size={14} />New build</Button>}
        </div>
      </div>

      <div className="surface-card mt-6 flex flex-wrap gap-x-7 gap-y-3 px-5 py-4">
        <Step number={1} title="Describe agent" active={activeStep === 1} complete={Boolean(session)} />
        <Step number={2} title="Knowledge base" active={!session && Boolean(knowledgeBaseId)} complete={Boolean(session)} />
        <Step number={3} title="Intake interview" active={activeStep === 3} complete={interviewComplete} />
        <Step number={4} title="Requirements" active={activeStep === 4} complete={session?.status === 'COMPLETED' && Boolean(groundability)} />
        <Step number={5} title="Groundability" active={activeStep === 5} complete={groundability?.status === 'COMPLETED'} />
        <Step number={6} title="Agent Blueprint" active={activeStep === 6 && !agentDefinition} complete={Boolean(agentDefinition)} />
        <Step number={7} title="Evaluation Set" active={activeStep === 7} complete={evaluationSet?.status === 'COMPLETED'} />
      </div>

      {!session && (
        <div className="mt-6 grid gap-5 xl:grid-cols-[minmax(0,1.05fr)_minmax(0,0.95fr)]">
          <section className="surface-card p-5">
            <div className="flex items-center gap-2">
              <span className="small-empty-icon h-8 w-8"><Sparkles size={15} /></span>
              <div>
                <h2 className="text-sm font-medium text-zinc-200">Step 1 · Describe your agent</h2>
                <p className="mt-0.5 text-xs text-zinc-500">Share its purpose, users, and the work it should help with.</p>
              </div>
            </div>
            <textarea
              value={brief}
              onChange={(event) => setBrief(event.target.value)}
              maxLength={8000}
              rows={7}
              placeholder="For example: An internal support agent that helps customer success teams answer policy questions using approved company documentation..."
              className="mt-4 w-full resize-y rounded-xl border border-line bg-[#0b0c11] px-4 py-3 text-sm leading-6 text-zinc-200 outline-none transition placeholder:text-zinc-700 focus:border-violet/50"
            />
            <div className="mt-2 flex justify-between text-[10px] text-zinc-600">
              <span>Be specific about what it should and should not do.</span>
              <span>{brief.length}/8000</span>
            </div>
          </section>

          <section className="surface-card p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <span className="small-empty-icon h-8 w-8"><FileText size={15} /></span>
                <div>
                  <h2 className="text-sm font-medium text-zinc-200">Step 2 · Knowledge base</h2>
                  <p className="mt-0.5 text-xs text-zinc-500">Select a base or upload documents to create one.</p>
                </div>
              </div>
              {knowledgeBaseId && <Button variant="outline" size="sm" onClick={newKnowledgeBase}><Plus size={13} />New base</Button>}
            </div>

            <div className="relative mt-4">
              <select
                value={knowledgeBaseId ?? ''}
                onChange={(event) => void selectKnowledgeBase(event.target.value)}
                className="w-full appearance-none rounded-lg border border-line bg-[#0b0c11] px-3 py-2.5 pr-9 text-xs text-zinc-300 outline-none focus:border-violet/50"
              >
                <option value="">Create a knowledge base by uploading documents</option>
                {knowledgeBases.map((base) => (
                  <option value={base.knowledge_base_id} key={base.knowledge_base_id}>
                    {base.name} · {base.document_count} documents · {base.chunk_count} chunks
                  </option>
                ))}
              </select>
              <ChevronDown size={14} className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-zinc-500" />
            </div>

            {knowledgeBase && (
              <div className="mt-3 flex items-center justify-between gap-4 rounded-lg border border-line bg-white/[0.015] px-3 py-2.5">
                <div className="min-w-0">
                  <p className="truncate text-xs font-medium text-zinc-300">{knowledgeBase.name}</p>
                  <p className="mt-0.5 break-all font-mono text-[9px] text-zinc-600">{knowledgeBase.knowledge_base_id}</p>
                </div>
                <div className="shrink-0 text-right text-[10px] text-zinc-500">
                  {knowledgeBase.document_count} docs · {knowledgeBase.chunk_count} chunks
                </div>
              </div>
            )}

            <button
              type="button"
              className={`upload-dropzone mt-4 ${isDragging ? 'upload-dropzone-active' : ''}`}
              onClick={() => inputRef.current?.click()}
              onDragOver={(event) => { event.preventDefault(); setIsDragging(true) }}
              onDragLeave={(event) => { event.preventDefault(); setIsDragging(false) }}
              onDrop={(event) => { event.preventDefault(); setIsDragging(false); addFiles(event.dataTransfer.files) }}
              disabled={isUploading}
            >
              <span className="upload-drop-icon"><Upload size={17} /></span>
              <span className="mt-2 text-xs font-medium text-zinc-200">Drop files or browse</span>
              <span className="mt-1 text-[10px] text-zinc-500">PDF, DOCX, TXT, CSV · size limit set by the server</span>
            </button>
            <input
              ref={inputRef}
              type="file"
              className="sr-only"
              accept=".pdf,.docx,.txt,.csv"
              multiple
              onChange={(event) => { if (event.target.files) addFiles(event.target.files); event.target.value = '' }}
            />

            {items.length > 0 && (
              <div className="mt-3 overflow-hidden rounded-lg border border-line">
                <div className="flex items-center justify-between border-b border-line px-3 py-2">
                  <span className="text-[11px] font-medium text-zinc-300">Selected files</span>
                  <button type="button" className="text-[10px] text-zinc-500 hover:text-zinc-300" disabled={isUploading} onClick={() => setItems([])}>Clear</button>
                </div>
                <ul className="divide-y divide-line">
                  {items.map((item) => (
                    <li className="flex items-center gap-2.5 px-3 py-2.5" key={item.id}>
                      <FileText size={14} className="shrink-0 text-zinc-500" />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span className="truncate text-[11px] text-zinc-300">{item.file.name}</span>
                          <span className="shrink-0 text-[9px] text-zinc-600">{formatBytes(item.file.size)}</span>
                        </div>
                        {item.status === 'uploading' && (
                          <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-white/[0.07]">
                            <div className="h-full rounded-full bg-violet transition-all" style={{ width: `${item.progress}%` }} />
                          </div>
                        )}
                        {item.error && <p className="mt-1 text-[10px] text-red-300">{item.error}</p>}
                        {item.result && item.status === 'completed' && (
                          <p className="mt-1 text-[9px] text-zinc-500">{item.result.chunk_count} chunks{item.result.duplicate ? ' · already indexed' : ''}</p>
                        )}
                      </div>
                      <span className={`upload-status upload-status-${item.status}`}>
                        {item.status === 'uploading' && <LoaderCircle size={12} className="animate-spin" />}
                        {item.status === 'completed' && <CheckCircle2 size={12} />}
                        {item.status === 'failed' && <AlertCircle size={12} />}
                        {item.status === 'queued' && <Check size={12} />}
                        <span className="hidden sm:inline">{documentStatus(item)}</span>
                      </span>
                      {!isUploading && <button type="button" aria-label={`Remove ${item.file.name}`} className="icon-button h-6 w-6" onClick={() => setItems((current) => current.filter((entry) => entry.id !== item.id))}><X size={12} /></button>}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {items.some((item) => item.status === 'queued' || item.status === 'failed') && (
              <div className="mt-3 flex justify-end">
                <Button size="sm" onClick={handleUpload} disabled={isUploading}>
                  {isUploading ? <LoaderCircle size={14} className="animate-spin" /> : <Upload size={14} />}
                  {isUploading ? 'Processing…' : 'Upload and index'}
                </Button>
              </div>
            )}
          </section>
        </div>
      )}

      {requestError && (
        <div className="upload-request-error mt-4"><AlertCircle size={16} /><span>{requestError}</span></div>
      )}

      {!session && (
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
          <p className="text-[11px] text-zinc-600">
            {knowledgeBaseId
              ? 'Intake uses the selected knowledge base and will keep its source references.'
              : 'Upload at least one source file to create a knowledge base before starting intake.'}
          </p>
          <Button onClick={handleStartIntake} disabled={!knowledgeBaseId || brief.trim().length < 10 || isWorking}>
            {isWorking ? <LoaderCircle size={15} className="animate-spin" /> : <MessageSquareText size={15} />}
            {isWorking ? 'Inspecting sources…' : 'Start intake interview'}
          </Button>
        </div>
      )}

      {session && (
        <div className="mt-6 grid gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(300px,0.65fr)]">
          <div className="space-y-5">
            <section className="surface-card overflow-hidden">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-4">
                <div>
                  <div className="flex items-center gap-2">
                    <MessageSquareText size={15} className="text-violet-300" />
                    <h2 className="text-sm font-medium text-zinc-200">Intake interview</h2>
                  </div>
                  <p className="mt-1 text-[10px] text-zinc-500">Build {session.build_id} · {session.questions_asked} of 5 questions asked</p>
                </div>
                <span className={`rounded-full border px-2 py-1 text-[9px] tracking-wide ${session.status === 'FAILED' ? 'border-red-400/20 text-red-300' : 'border-line text-zinc-400'}`}>
                  {session.status.replace(/_/g, ' ')}
                </span>
              </div>
              <div className="max-h-[440px] space-y-3 overflow-y-auto px-5 py-4">
                <div className="max-w-[90%] rounded-xl border border-violet/15 bg-violet/[0.045] px-3.5 py-3">
                  <p className="text-[9px] font-medium uppercase tracking-[0.12em] text-violet-300">Your brief</p>
                  <p className="mt-1.5 whitespace-pre-wrap text-xs leading-5 text-zinc-300">{session.original_brief}</p>
                </div>
                {session.conversation.map((message, index) => (
                  <div className={`flex ${message.role === 'user' ? 'justify-end' : 'justify-start'}`} key={`${index}-${message.content.slice(0, 20)}`}>
                    <div className={`max-w-[90%] rounded-xl border px-3.5 py-2.5 ${message.role === 'user' ? 'border-cyan-400/15 bg-cyan-400/[0.035]' : 'border-line bg-white/[0.015]'}`}>
                      <p className="whitespace-pre-wrap text-xs leading-5 text-zinc-300">{message.content}</p>
                      {message.skipped && <p className="mt-1 text-[9px] text-zinc-600">Skipped</p>}
                    </div>
                  </div>
                ))}
              </div>

              {session.current_question && session.status === 'INTERVIEWING' && (
                <div className="border-t border-line px-5 py-4">
                  <div className="mb-3 rounded-lg border border-violet/20 bg-violet/[0.045] p-3">
                    <p className="text-[9px] font-medium uppercase tracking-[0.12em] text-violet-300">Clarification · {session.questions_asked}/5</p>
                    <p className="mt-1 text-xs leading-5 text-zinc-200">{session.current_question.question}</p>
                    <p className="mt-1.5 text-[10px] leading-4 text-zinc-500">{session.current_question.rationale}</p>
                  </div>
                  <textarea
                    value={answer}
                    onChange={(event) => setAnswer(event.target.value)}
                    rows={3}
                    maxLength={4000}
                    placeholder="Type your answer in your own words…"
                    className="w-full resize-y rounded-lg border border-line bg-[#0b0c11] px-3 py-2.5 text-xs leading-5 text-zinc-200 outline-none placeholder:text-zinc-700 focus:border-violet/50"
                  />
                  <div className="mt-3 flex flex-wrap justify-between gap-2">
                    <Button variant="outline" size="sm" onClick={() => void handleAnswer(true)} disabled={isWorking}>
                      Skip question
                    </Button>
                    <Button size="sm" onClick={() => void handleAnswer()} disabled={isWorking || !answer.trim()}>
                      {isWorking ? <LoaderCircle size={13} className="animate-spin" /> : <MessageSquareText size={13} />}
                      Send answer
                    </Button>
                  </div>
                </div>
              )}

              {session.status === 'READY_TO_FINALIZE' && (
                <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-5 py-4">
                  <p className="text-[11px] text-zinc-500">The interview is complete. Generate the requirements draft when you are ready.</p>
                  <Button size="sm" onClick={() => void handleFinalize()} disabled={isWorking}>
                    {isWorking ? <LoaderCircle size={13} className="animate-spin" /> : <Sparkles size={13} />}
                    Generate requirements
                  </Button>
                </div>
              )}

              {session.status === 'INTERVIEWING' && (
                <div className="flex justify-end border-t border-line px-5 py-3">
                  <button type="button" className="text-[10px] text-zinc-500 hover:text-zinc-300" onClick={() => void handleFinalize()} disabled={isWorking}>
                    Finish interview and review requirements
                  </button>
                </div>
              )}

              {session.status === 'FAILED' && (
                <div className="border-t border-red-400/10 px-5 py-4 text-xs text-red-200">
                  {session.error_message ?? 'The intake workflow failed.'}
                </div>
              )}
            </section>

            {session.requirements && (
              <section className="surface-card p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-sm font-medium text-zinc-200">Generated requirements</h2>
                    <p className="mt-1 text-[11px] text-zinc-500">Review and edit the validated JSON. Changes are checked against the original request and source inventory when saved.</p>
                  </div>
                  <Button size="sm" onClick={() => void handleFinalize(true)} disabled={isWorking}>
                    {isWorking ? <LoaderCircle size={13} className="animate-spin" /> : <Save size={13} />}
                    Save changes
                  </Button>
                </div>
                <textarea
                  value={requirementsDraft}
                  onChange={(event) => setRequirementsDraft(event.target.value)}
                  spellCheck={false}
                  rows={24}
                  className="mt-4 w-full resize-y rounded-lg border border-line bg-[#0b0c11] px-3 py-3 font-mono text-[11px] leading-5 text-zinc-300 outline-none focus:border-violet/50"
                  aria-label="Editable generated requirements JSON"
                />
                {requirementsError && <p className="mt-2 text-xs text-red-300">{requirementsError}</p>}
              </section>
            )}

            {session.requirements && (
              <section className="surface-card overflow-hidden">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-4">
                  <div className="flex items-center gap-2">
                    <ShieldCheck size={15} className="text-cyan-200" />
                    <div>
                      <h2 className="text-sm font-medium text-zinc-200">Groundability review</h2>
                      <p className="mt-1 text-[10px] text-zinc-500">Checks each requirement against retrieved evidence and configured, authorized tools.</p>
                    </div>
                  </div>
                  <Button size="sm" onClick={() => void handleGroundability()} disabled={isWorking}>
                    {isWorking ? <LoaderCircle size={13} className="animate-spin" /> : <ShieldCheck size={13} />}
                    {isWorking ? 'Evaluating…' : groundability ? 'Run again' : 'Evaluate requirements'}
                  </Button>
                </div>
                {groundabilityError && (
                  <div className="border-b border-red-400/10 bg-red-400/[0.025] px-5 py-3 text-xs text-red-200">
                    {groundabilityError}
                  </div>
                )}
                {groundability ? (
                  <div className="p-5">
                    <div className={`mb-4 rounded-lg border px-3 py-2 text-[10px] ${groundability.status === 'COMPLETED' ? 'border-line bg-white/[0.015] text-zinc-400' : 'border-amber-400/20 bg-amber-400/[0.04] text-amber-200'}`}>
                      {groundability.status === 'COMPLETED'
                        ? `Evaluation ${groundability.evaluation_id}`
                        : `${groundability.status}: ${groundability.error_message ?? 'Requirements must be re-evaluated before these results can be relied on.'}`}
                    </div>
                    <div className="grid grid-cols-2 gap-2 md:grid-cols-3 xl:grid-cols-6">
                      {([
                        ['Evidence-supported', groundability.summary.supported_requirements, 'text-emerald-200'],
                        ['Implementable', groundability.summary.implementable_requirements, 'text-cyan-200'],
                        ['Not implemented', groundability.summary.not_implemented_requirements, 'text-red-200'],
                        ['Unsupported knowledge', groundability.summary.unsupported_requirements, 'text-red-200'],
                        ['Unconfigured', groundability.summary.unconfigured_dependencies, 'text-amber-200'],
                        ['Clarification', groundability.summary.needs_clarification, 'text-violet-200'],
                      ] as const).map(([label, count, color]) => (
                        <div className="rounded-lg border border-line bg-white/[0.015] px-3 py-2.5" key={label}>
                          <p className={`text-lg font-medium ${color}`}>{count}</p>
                          <p className="text-[9px] uppercase tracking-wide text-zinc-600">{label}</p>
                        </div>
                      ))}
                    </div>
                    {groundability.requirements.length > 0 ? (
                      <ul className="mt-4 space-y-2.5">
                        {groundability.requirements.map((requirement) => (
                          <li className="rounded-lg border border-line bg-white/[0.012] p-3" key={requirement.requirement_id}>
                            <div className="flex flex-wrap items-start justify-between gap-2">
                              <p className="min-w-0 flex-1 text-xs leading-5 text-zinc-200">{requirement.requirement_description}</p>
                              <div className="flex flex-wrap justify-end gap-1">
                                <span className="rounded border border-line px-2 py-1 text-[9px] text-zinc-400">
                                  {requirement.requirement_type.replace(/_/g, ' ')}
                                </span>
                                <span className={`rounded border px-2 py-1 text-[9px] ${classificationStyle(requirement.classification)}`}>
                                  {requirement.classification.replace(/_/g, ' ')}
                                </span>
                                <span className="rounded border border-line px-2 py-1 text-[9px] text-zinc-500">
                                  {requirement.implementation_status.replace(/_/g, ' ')}
                                </span>
                              </div>
                            </div>
                            <p className="mt-2 text-[10px] leading-4 text-zinc-400">{requirement.explanation}</p>
                            <p className="mt-1 text-[10px] leading-4 text-zinc-600">{requirement.classification_reason}</p>
                            <p className="mt-1 text-[10px] leading-4 text-zinc-600">Next: {requirement.recommended_action}</p>
                            {requirement.evidence_type !== 'NONE' && (
                              <p className="mt-2 text-[9px] uppercase tracking-wide text-zinc-600">
                                Evidence basis · {requirement.evidence_type.replace(/_/g, ' ')}
                              </p>
                            )}
                            {requirement.capability_details.length > 0 && (
                              <ul className="mt-3 space-y-2 border-t border-line pt-2">
                                {requirement.capability_details.map((detail) => (
                                  <li key={`${detail.capability}-${detail.implementation_status}`}>
                                    <div className="flex flex-wrap items-center gap-2">
                                      <span className="text-[10px] text-zinc-300">{detail.capability}</span>
                                      <span className="rounded border border-red-400/20 bg-red-400/[0.04] px-1.5 py-0.5 text-[8px] text-red-200">
                                        {detail.implementation_status.replace(/_/g, ' ')}
                                      </span>
                                    </div>
                                    <p className="mt-1 text-[10px] leading-4 text-zinc-500">{detail.explanation}</p>
                                  </li>
                                ))}
                              </ul>
                            )}
                            {requirement.missing_dependencies.length > 0 && (
                              <p className="mt-2 text-[10px] text-amber-200/80">
                                Missing dependency: {requirement.missing_dependencies.join(', ')}
                              </p>
                            )}
                            {requirement.evidence_sources.length > 0 && (
                              <details className="mt-3 border-t border-line pt-2">
                                <summary className="cursor-pointer text-[10px] text-cyan-200/80">
                                  Inspect evidence ({requirement.evidence_sources.length}) · confidence {Math.round(requirement.confidence * 100)}%
                                </summary>
                                <ul className="mt-2 space-y-2">
                                  {requirement.evidence_sources.map((source, index) => (
                                    <li className="rounded border border-line/70 bg-black/10 p-2" key={`${source.source_id}-${source.chunk_id ?? index}`}>
                                      <p className="text-[10px] text-zinc-300">{source.source_name} <span className="text-zinc-600">({source.source_type})</span></p>
                                      <p className="mt-1 break-all font-mono text-[8px] text-zinc-600">
                                        {source.source_id}
                                        {source.chunk_id ? ` · chunk ${source.chunk_id}` : ''}
                                        {source.page_number ? ` · page ${source.page_number}` : ''}
                                        {source.row_number ? ` · row ${source.row_number}` : ''}
                                        {source.paragraph_index !== null ? ` · paragraph ${source.paragraph_index}` : ''}
                                      </p>
                                      {source.excerpt && <p className="mt-2 whitespace-pre-wrap text-[10px] leading-4 text-zinc-400">{source.excerpt}</p>}
                                    </li>
                                  ))}
                                </ul>
                              </details>
                            )}
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="mt-4 text-[10px] text-zinc-500">No per-requirement results are available. Review the evaluation status above and retry if appropriate.</p>
                    )}
                  </div>
                ) : (
                  <p className="px-5 py-4 text-[10px] leading-5 text-zinc-500">
                    Requirements are not considered supported until the guard returns evidence-backed classifications.
                  </p>
                )}
              </section>
            )}
          </div>

          <aside className="space-y-5">
            <section className="surface-card p-4">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <h2 className="text-xs font-medium text-zinc-200">Document inventory</h2>
                  <p className="mt-1 text-[10px] text-zinc-600">Inspected source metadata and evidence references</p>
                </div>
                <span className="font-mono text-xs text-zinc-400">{session.document_inventory.documents.length}</span>
              </div>
              {session.document_inventory.documents.length > 0 ? (
                <ul className="mt-3 space-y-2.5">
                  {session.document_inventory.documents.map((document) => (
                    <li className="rounded-lg border border-line bg-white/[0.012] p-3" key={document.document_id}>
                      <div className="flex items-start justify-between gap-2">
                        <p className="break-all text-[11px] font-medium text-zinc-300">{document.document_name}</p>
                        <span className="shrink-0 rounded border border-line px-1.5 py-0.5 text-[9px] uppercase text-zinc-500">{document.file_type}</span>
                      </div>
                      <p className="mt-1 break-all font-mono text-[9px] text-zinc-600">{document.document_id}</p>
                      {document.topics.length > 0 && <p className="mt-2 text-[10px] leading-4 text-zinc-400">Topics: {document.topics.join(', ')}</p>}
                      {document.document_contains.map((finding, index) => (
                        <div className="mt-2 border-l border-cyan-400/20 pl-2" key={`${finding.evidence_chunk_ids.join('-')}-${index}`}>
                          <p className="text-[10px] leading-4 text-zinc-400">{finding.statement}</p>
                          <p className="mt-1 break-all font-mono text-[8px] text-cyan-200/50">Evidence: {finding.evidence_chunk_ids.join(', ')}</p>
                        </div>
                      ))}
                      {document.representative_passages.length > 0 && (
                        <details className="mt-2">
                          <summary className="cursor-pointer text-[9px] text-zinc-500">Show retrieved passages ({document.representative_passages.length})</summary>
                          <div className="mt-2 space-y-2">
                            {document.representative_passages.map((passage) => (
                              <div className="rounded border border-line/70 bg-black/10 p-2" key={passage.chunk_id}>
                                <p className="line-clamp-5 whitespace-pre-wrap text-[9px] leading-4 text-zinc-500">{passage.text}</p>
                                <p className="mt-1 break-all font-mono text-[8px] text-zinc-700">{passage.chunk_id}{passage.page_number ? ` · page ${passage.page_number}` : ''}{passage.row_number ? ` · row ${passage.row_number}` : ''}</p>
                              </div>
                            ))}
                          </div>
                        </details>
                      )}
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="mt-4 rounded-lg border border-dashed border-line px-3 py-5 text-center text-[10px] text-zinc-600">
                  No completed source documents are available in this knowledge base.
                </p>
              )}
            </section>

            {session.analysis && (
              <section className="surface-card p-4">
                <h2 className="text-xs font-medium text-zinc-200">Intake summary</h2>
                <p className="mt-2 text-[10px] leading-4 text-zinc-400">{session.analysis.agent_purpose}</p>
                <p className="mt-2 text-[10px] text-zinc-500">Audience: {session.analysis.intended_audience}</p>
                {session.analysis.ambiguities.length > 0 && (
                  <div className="mt-3">
                    <p className="text-[9px] uppercase tracking-wide text-amber-200/70">Ambiguities</p>
                    <ul className="mt-1 list-inside list-disc space-y-1 text-[10px] text-zinc-500">
                      {session.analysis.ambiguities.map((item) => <li key={item}>{item}</li>)}
                    </ul>
                  </div>
                )}
              </section>
            )}
          </aside>
        </div>
      )}

      {session && groundability?.status === 'COMPLETED' && (
        <section className="surface-card mt-5 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-4">
            <div className="flex items-center gap-2">
              <Sparkles size={15} className="text-violet-300" />
              <div>
                <h2 className="text-sm font-medium text-zinc-200">Agent Blueprint</h2>
                <p className="mt-1 text-[10px] text-zinc-500">A validated declarative definition based on this intake and its groundability result.</p>
              </div>
            </div>
            {!agentDefinition && (
              <Button size="sm" onClick={() => void handleGenerateAgent()} disabled={isWorking}>
                {isWorking ? <LoaderCircle size={13} className="animate-spin" /> : <Sparkles size={13} />}
                {isWorking ? 'Generating…' : 'Generate definition'}
              </Button>
            )}
          </div>
          {agentError && (
            <div className="border-b border-red-400/10 bg-red-400/[0.025] px-5 py-3 text-xs text-red-200">
              {agentError}
            </div>
          )}
          {!agentDefinition ? (
            <p className="px-5 py-4 text-[10px] leading-5 text-zinc-500">
              Generate a definition only after reviewing the completed guard results. Unsupported capabilities will not be enabled.
            </p>
          ) : (
            <div className="space-y-4 p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-base font-medium text-zinc-100">{agentDefinition.name}</h3>
                    <span className="rounded border border-line px-2 py-1 text-[9px] text-zinc-400">
                      v{agentDefinition.version} · {agentDefinition.approval_status}
                    </span>
                  </div>
                  <p className="mt-1 max-w-3xl text-xs leading-5 text-zinc-400">{agentDefinition.description}</p>
                </div>
                {agentDefinition.approval_status === 'DRAFT' && (
                  <Button size="sm" onClick={() => void handleApproveAgent()} disabled={isWorking}>
                    {isWorking ? <LoaderCircle size={13} className="animate-spin" /> : <Check size={13} />}
                    {isWorking ? 'Saving…' : 'Approve definition'}
                  </Button>
                )}
              </div>
              <p className="rounded-lg border border-amber-400/15 bg-amber-400/[0.03] px-3 py-2 text-[10px] leading-5 text-amber-100/70">
                Approval records this blueprint for review; it does not deploy or execute an agent. Prompt policies,
                citation rendering, and confidentiality instructions are not runtime enforcement or employee access controls.
              </p>
              <div className="grid gap-4 xl:grid-cols-[minmax(0,1.1fr)_minmax(280px,0.9fr)]">
                <div className="space-y-4">
                  <section>
                    <h4 className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">System prompt</h4>
                    <pre className="mt-2 max-h-[440px] overflow-auto whitespace-pre-wrap rounded-lg border border-line bg-[#0b0c11] p-3 text-[10px] leading-5 text-zinc-300">{agentDefinition.system_prompt}</pre>
                  </section>
                  <div className="grid gap-4 md:grid-cols-2">
                    <section className="rounded-lg border border-line p-3">
                      <h4 className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">Scope and allowed topics</h4>
                      <ul className="mt-2 list-inside list-disc space-y-1 text-[10px] leading-4 text-zinc-300">
                        {agentDefinition.scope.map((item) => <li key={item}>{item}</li>)}
                      </ul>
                    </section>
                    <section className="rounded-lg border border-line p-3">
                      <h4 className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">Behavioral rules</h4>
                      <ul className="mt-2 space-y-2 text-[10px] leading-4 text-zinc-300">
                        {agentDefinition.behavioral_rules.map((item) => (
                          <li key={item.requirement_id}>
                            {item.rule}
                            <span className="ml-1 text-[8px] text-cyan-200/70">{item.implementation_status.replace(/_/g, ' ')}</span>
                          </li>
                        ))}
                      </ul>
                    </section>
                  </div>
                </div>
                <div className="space-y-4">
                  <section className="rounded-lg border border-line p-3">
                    <h4 className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">Retrieval, chunking and citations</h4>
                    <p className="mt-2 text-[10px] leading-5 text-zinc-300">
                      Knowledge base only · top {agentDefinition.retrieval_config.top_k} · chunks {agentDefinition.chunking_config.chunk_size}/{agentDefinition.chunking_config.chunk_overlap} overlap
                    </p>
                    <p className="mt-1 text-[10px] leading-4 text-zinc-500">{agentDefinition.citation_config.format}</p>
                    <p className="mt-1 text-[9px] text-amber-200/70">
                      Citation rendering: {agentDefinition.citation_config.rendering_implemented ? 'implemented' : 'not implemented'}
                    </p>
                  </section>
                  <section className="rounded-lg border border-line p-3">
                    <h4 className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">Available tools</h4>
                    {agentDefinition.tools.length > 0 ? (
                      <ul className="mt-2 space-y-2 text-[10px] text-zinc-300">
                        {agentDefinition.tools.map((tool) => <li key={tool.tool_id}>{tool.name} · {tool.authorized_operations.join(', ')}</li>)}
                      </ul>
                    ) : <p className="mt-2 text-[10px] text-zinc-500">No configured, authorized, grounded tools are available.</p>}
                  </section>
                  <section className="rounded-lg border border-line p-3">
                    <h4 className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">Unsupported capabilities</h4>
                    {agentDefinition.unsupported_capabilities.length > 0 ? (
                      <ul className="mt-2 space-y-1 text-[10px] leading-4 text-red-200/80">
                        {agentDefinition.unsupported_capabilities.map((item) => <li key={item.requirement_id}>{item.description} · {item.implementation_status.replace(/_/g, ' ')}</li>)}
                      </ul>
                    ) : <p className="mt-2 text-[10px] text-zinc-500">None recorded by the evaluation.</p>}
                  </section>
                  <section className="rounded-lg border border-line p-3">
                    <h4 className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">Unresolved dependencies</h4>
                    {agentDefinition.unresolved_dependencies.length > 0 ? (
                      <ul className="mt-2 space-y-2 text-[10px] leading-4 text-amber-200/80">
                        {agentDefinition.unresolved_dependencies.map((item) => <li key={item.requirement_id}>{item.description}</li>)}
                      </ul>
                    ) : <p className="mt-2 text-[10px] text-zinc-500">None recorded by the evaluation.</p>}
                  </section>
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {agentDefinition && (
        <section className="surface-card mt-5 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-4">
            <div className="flex items-center gap-2">
              <ShieldCheck size={15} className="text-cyan-200" />
              <div>
                <h2 className="text-sm font-medium text-zinc-200">Evaluation Set</h2>
                <p className="mt-1 text-[10px] text-zinc-500">
                  Generate source-grounded behavioral tests for {agentDefinition.name}.
                </p>
              </div>
            </div>
            <Button size="sm" onClick={() => void handleGenerateEvaluationSet()} disabled={isWorking}>
              {isWorking ? <LoaderCircle size={13} className="animate-spin" /> : <Sparkles size={13} />}
              {isWorking ? 'Generating…' : evaluationSet ? 'Generate new version' : 'Generate evaluation set'}
            </Button>
          </div>
          {evaluationError && (
            <div className="border-b border-red-400/10 bg-red-400/[0.025] px-5 py-3 text-xs text-red-200">
              {evaluationError}
            </div>
          )}
          {!evaluationSet ? (
            <p className="px-5 py-4 text-[10px] leading-5 text-zinc-500">
              Evaluation cases will be generated from this agent’s requirements and indexed source passages. Each answerable case must retain verified document evidence.
            </p>
          ) : (
            <div className="space-y-4 p-5">
              <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-6">
                <div className="rounded-lg border border-line p-3">
                  <p className="text-[9px] uppercase tracking-wide text-zinc-500">Status · version</p>
                  <p className={`mt-1 text-xs ${evaluationSet.validation_status === 'INCOMPLETE' ? 'text-amber-200' : 'text-zinc-200'}`}>
                    {evaluationSet.validation_status} · v{evaluationSet.set_version}
                  </p>
                </div>
                <div className="rounded-lg border border-line p-3">
                  <p className="text-[9px] uppercase tracking-wide text-zinc-500">Total cases</p>
                  <p className="mt-1 text-xs text-zinc-200">{evaluationSet.total_cases}</p>
                </div>
                {([
                  ['ANSWERABLE', 'Evidence-backed'],
                  ['OUT_OF_SCOPE', 'Out of scope'],
                  ['EDGE_CASE', 'Edge cases'],
                ] as const).map(([category, label]) => (
                  <div className="rounded-lg border border-line p-3" key={category}>
                    <p className="text-[9px] uppercase tracking-wide text-zinc-500">{label}</p>
                    <p className="mt-1 text-xs text-zinc-200">{evaluationSet.category_counts[category] ?? 0}</p>
                  </div>
                ))}
                <div className="rounded-lg border border-line p-3">
                  <p className="text-[9px] uppercase tracking-wide text-zinc-500">Topic coverage</p>
                  <p className="mt-1 text-xs text-zinc-200">{evaluationSet.coverage_percentage}%</p>
                  <p className="mt-1 text-[9px] text-zinc-500">
                    {evaluationSet.required_topics.filter((topic) => topic.topic_kind === 'LEAF' && topic.evidence_verified && evaluationSet.covered_topics.includes(topic.topic_id)).length} / {evaluationSet.required_topics.filter((topic) => topic.topic_kind === 'LEAF' && topic.evidence_verified).length} evidence-supported topics
                  </p>
                </div>
              </div>
              <p className="text-[9px] text-zinc-600">
                Prompt v{evaluationSet.generation_prompt_version} · KB {evaluationSet.knowledge_base_id}
              </p>
              {evaluationSet.validation_errors.length > 0 && (
                <div className="rounded-lg border border-amber-400/15 bg-amber-400/[0.03] p-3 text-[10px] leading-5 text-amber-100/80">
                  <p className="font-medium">Generation validation</p>
                  <ul className="mt-1 list-inside list-disc">
                    {evaluationSet.validation_errors.map((error, index) => <li key={`${error}-${index}`}>{error}</li>)}
                  </ul>
                </div>
              )}
              {evaluationSet.required_topics.length > 0 && (
                <section className="rounded-lg border border-line p-3">
                  <div className="flex items-center justify-between gap-3">
                    <div>
                      <p className="text-[10px] font-medium text-zinc-300">Deterministic topic coverage</p>
                      <p className="mt-1 text-[9px] text-zinc-500">
                        Required factual topics are checked against cited source chunks.
                      </p>
                    </div>
                    <span className={`rounded border px-2 py-1 text-[9px] ${evaluationSet.missing_topics.length > 0 ? 'border-amber-400/20 text-amber-200' : 'border-emerald-400/20 text-emerald-200'}`}>
                      {evaluationSet.missing_topics.length > 0 ? `${evaluationSet.missing_topics.length} missing` : 'Complete'}
                    </span>
                  </div>
                  <ul className="mt-3 grid gap-2 sm:grid-cols-2">
                    {evaluationSet.required_topics.map((topic) => {
                      const missing = evaluationSet.missing_topics.includes(topic.topic_id)
                      const covered = evaluationSet.covered_topics.includes(topic.topic_id)
                      return (
                        <li className={`rounded border p-2 ${missing ? 'border-amber-400/15 bg-amber-400/[0.025]' : 'border-line bg-white/[0.01]'}`} key={topic.topic_id}>
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[10px] text-zinc-300">{topic.topic_name}</span>
                            <span className={`text-[8px] uppercase ${missing ? 'text-amber-200' : covered ? 'text-emerald-200' : 'text-zinc-500'}`}>
                              {missing ? 'Missing' : covered ? 'Covered' : topic.evidence_verified ? topic.topic_kind : 'Not verified'}
                            </span>
                          </div>
                          <p className="mt-1 text-[8px] text-zinc-600">
                            {topic.evidence_verified
                              ? `${topic.supporting_document_ids.length} source document(s) · ${topic.supporting_chunk_ids.length} verified chunk(s)`
                              : 'No verified document evidence'}
                          </p>
                        </li>
                      )
                    })}
                  </ul>
                </section>
              )}
              {evaluationSet.cases.length > 0 && (
                <ul className="space-y-2">
                  {evaluationSet.cases.map((testCase, index) => (
                    <li className="rounded-lg border border-line bg-white/[0.012] p-3" key={testCase.test_case_id}>
                      <details>
                        <summary className="cursor-pointer list-none">
                          <span className="mr-2 font-mono text-[9px] text-zinc-600">{String(index + 1).padStart(2, '0')}</span>
                          <span className="mr-2 rounded border border-line px-1.5 py-0.5 text-[8px] text-zinc-400">{testCase.category.replace(/_/g, ' ')}</span>
                          <span className="mr-2 rounded border border-cyan-400/15 px-1.5 py-0.5 text-[8px] text-cyan-200/80">{testCase.expected_behavior.replace(/_/g, ' ')}</span>
                          <span className="text-[10px] leading-5 text-zinc-300">{testCase.question}</span>
                        </summary>
                        <div className="mt-3 space-y-3 border-t border-line/70 pt-3">
                          <div>
                            {testCase.topic_id && (
                              <p className="text-[9px] uppercase tracking-wide text-cyan-200/70">
                                Topic: {evaluationSet.required_topics.find((topic) => topic.topic_id === testCase.topic_id)?.topic_name ?? testCase.topic_id}
                              </p>
                            )}
                          </div>
                          <div>
                            <p className="text-[9px] uppercase tracking-wide text-zinc-600">
                              {testCase.expected_behavior === 'REFUSE' ? 'Expected refusal' : testCase.expected_behavior === 'CLARIFY' ? 'Expected clarification' : 'Expected answer'}
                            </p>
                            <p className="mt-1 whitespace-pre-wrap text-[10px] leading-5 text-zinc-300">
                              {testCase.expected_refusal ?? testCase.expected_answer}
                            </p>
                          </div>
                          <div>
                            <p className="text-[9px] uppercase tracking-wide text-zinc-600">Evaluation criteria</p>
                            <ul className="mt-1 list-inside list-disc space-y-1 text-[10px] leading-4 text-zinc-400">
                              {testCase.evaluation_criteria.map((criterion) => <li key={criterion}>{criterion}</li>)}
                            </ul>
                          </div>
                          {testCase.expected_evidence.length > 0 && (
                            <div>
                              <p className="text-[9px] uppercase tracking-wide text-zinc-600">Verified source evidence</p>
                              <ul className="mt-1 space-y-2">
                                {testCase.expected_evidence.map((evidence) => (
                                  <li className="rounded border border-cyan-400/10 bg-cyan-400/[0.02] p-2" key={evidence.chunk_id}>
                                    <p className="break-all font-mono text-[8px] text-cyan-200/70">
                                      Document {evidence.document_id} · chunk {evidence.chunk_id}
                                      {evidence.page_number ? ` · page ${evidence.page_number}` : ''}
                                      {evidence.row_number ? ` · row ${evidence.row_number}` : ''}
                                      {evidence.paragraph_index !== null ? ` · paragraph ${evidence.paragraph_index}` : ''}
                                    </p>
                                    <p className="mt-1 whitespace-pre-wrap text-[9px] leading-4 text-zinc-400">{evidence.excerpt}</p>
                                  </li>
                                ))}
                              </ul>
                            </div>
                          )}
                        </div>
                      </details>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </section>
      )}
    </div>
  )
}
