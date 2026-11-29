import axios from 'axios'
import {
  AlertCircle,
  CheckCircle2,
  LoaderCircle,
  MessageSquareText,
  Send,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { Button } from '@/components/ui/button'
import {
  approveAgentDefinition,
  executeAgentQuery,
  getRuntimeMetadata,
  listAgentDefinitions,
  listAgentExecutions,
  type AgentDefinition,
  type RuntimeExecution,
  type RuntimeMetadata,
} from '@/lib/api'

function messageFrom(error: unknown): string {
  if (axios.isAxiosError<{ error?: { message?: string } }>(error)) {
    return error.response?.data.error?.message ?? 'The runtime service could not be reached.'
  }
  return error instanceof Error ? error.message : 'An unexpected error occurred.'
}

export function Playground() {
  const [agents, setAgents] = useState<AgentDefinition[]>([])
  const [agentId, setAgentId] = useState('')
  const [metadata, setMetadata] = useState<RuntimeMetadata | null>(null)
  const [executions, setExecutions] = useState<RuntimeExecution[]>([])
  const [query, setQuery] = useState('')
  const [isLoading, setIsLoading] = useState(true)
  const [isRunning, setIsRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    void listAgentDefinitions().then((items) => {
      if (!active) return
      setAgents(items)
      setAgentId(items[0]?.agent_id ?? '')
    }).catch((loadError: unknown) => {
      if (active) setError(messageFrom(loadError))
    }).finally(() => {
      if (active) setIsLoading(false)
    })
    return () => { active = false }
  }, [])

  useEffect(() => {
    let active = true
    setMetadata(null)
    setExecutions([])
    if (!agentId) return () => { active = false }
    setError(null)
    void Promise.all([getRuntimeMetadata(agentId), listAgentExecutions(agentId)]).then(([meta, history]) => {
      if (!active) return
      setMetadata(meta)
      setExecutions(history)
    }).catch((loadError: unknown) => {
      if (active) setError(messageFrom(loadError))
    })
    return () => { active = false }
  }, [agentId])

  const handleApprove = async () => {
    if (!agentId || isRunning) return
    setIsRunning(true)
    setError(null)
    try {
      await approveAgentDefinition(agentId)
      const [meta, updatedAgents] = await Promise.all([
        getRuntimeMetadata(agentId),
        listAgentDefinitions(),
      ])
      setMetadata(meta)
      setAgents(updatedAgents)
    } catch (approveError) {
      setError(messageFrom(approveError))
    } finally {
      setIsRunning(false)
    }
  }

  const handleExecute = async () => {
    if (!agentId || !query.trim() || isRunning) return
    setIsRunning(true)
    setError(null)
    try {
      const result = await executeAgentQuery(agentId, query.trim(), metadata?.version)
      setExecutions((prev) => [result, ...prev])
      setQuery('')
    } catch (execError) {
      setError(messageFrom(execError))
      try {
        setExecutions(await listAgentExecutions(agentId))
      } catch {
        // Keep primary execution error visible.
      }
    } finally {
      setIsRunning(false)
    }
  }

  return (
    <div className="page-enter">
      <div className="eyebrow"><span className="eyebrow-line" /> GENERIC AGENT RUNTIME</div>
      <div className="mt-3 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="page-title">Playground</h1>
          <p className="mt-2 max-w-2xl text-sm text-zinc-500">
            Execute queries against any approved declarative AgentDefinition with knowledge-base isolation, provenance citations, and contract checks.
          </p>
        </div>
      </div>

      <section className="surface-card mt-6 p-5">
        <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_auto] md:items-end">
          <label className="grid gap-2 text-xs text-zinc-400">
            Approved agent definition
            <select
              value={agentId}
              onChange={(event) => setAgentId(event.target.value)}
              className="rounded-lg border border-line bg-[#0b0c11] px-3 py-2.5 text-sm text-zinc-200 outline-none focus:border-violet/50"
            >
              <option value="">Select an agent</option>
              {agents.map((agent) => (
                <option key={agent.agent_id} value={agent.agent_id}>
                  {agent.name} · v{agent.version} · {agent.approval_status}
                </option>
              ))}
            </select>
          </label>
          {metadata && !metadata.runtime_ready && metadata.approval_status === 'DRAFT' && (
            <Button size="sm" onClick={() => void handleApprove()} disabled={isRunning}>
              <ShieldCheck size={14} />
              Approve v{metadata.version} for runtime
            </Button>
          )}
        </div>

        {metadata && (
          <div className="mt-4 grid gap-3 border-t border-line pt-4 text-[11px] text-zinc-400 md:grid-cols-3">
            <div>
              <p className="text-[10px] uppercase tracking-wide text-zinc-500">Runtime status</p>
              <p className={`mt-1 ${metadata.runtime_ready ? 'text-emerald-300' : 'text-amber-200'}`}>
                {metadata.runtime_ready ? `READY · v${metadata.version}` : metadata.unavailable_reason ?? 'UNAVAILABLE'}
              </p>
            </div>
            <div>
              <p className="text-[10px] uppercase tracking-wide text-zinc-500">Assigned knowledge base</p>
              <p className="mt-1 break-all font-mono text-[10px] text-zinc-300">{metadata.knowledge_base_id}</p>
            </div>
            <div>
              <p className="text-[10px] uppercase tracking-wide text-zinc-500">Retrieval & tools</p>
              <p className="mt-1 text-zinc-300">top_k {metadata.retrieval_config.top_k} · {metadata.tools.length} authorized tool(s)</p>
            </div>
          </div>
        )}
      </section>

      {error && (
        <div className="mt-4 flex gap-2 rounded-lg border border-red-400/20 bg-red-400/[0.04] p-3 text-xs text-red-200">
          <AlertCircle size={15} className="shrink-0" />
          {error}
        </div>
      )}

      {metadata && (
        <section className="surface-card mt-5 p-5">
          <label className="grid gap-2 text-xs text-zinc-400">
            Ask a question within {metadata.name}’s scope
            <textarea
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              rows={3}
              maxLength={4000}
              placeholder="Ask a grounded question or test an out-of-scope refusal..."
              className="w-full resize-y rounded-lg border border-line bg-[#0b0c11] px-3 py-2.5 text-sm text-zinc-200 outline-none placeholder:text-zinc-700 focus:border-violet/50"
            />
          </label>
          <div className="mt-3 flex items-center justify-between gap-3">
            <span className="text-[10px] text-zinc-600">
              Unsupported capabilities and unconfigured integrations are never claimed.
            </span>
            <Button
              size="sm"
              onClick={() => void handleExecute()}
              disabled={!metadata.runtime_ready || !query.trim() || isRunning}
            >
              {isRunning ? <LoaderCircle size={14} className="animate-spin" /> : <Send size={14} />}
              {isRunning ? 'Executing…' : 'Execute query'}
            </Button>
          </div>
        </section>
      )}

      {isLoading && (
        <div className="mt-8 flex items-center gap-2 text-sm text-zinc-500">
          <LoaderCircle size={15} className="animate-spin" />
          Loading agents…
        </div>
      )}

      {!isLoading && agents.length === 0 && (
        <div className="surface-card mt-6 p-8 text-center">
          <MessageSquareText size={22} className="mx-auto text-violet-300" />
          <p className="mt-3 text-sm text-zinc-300">No saved agent definitions yet</p>
          <p className="mt-1 text-xs text-zinc-500">Complete a build and approve an AgentDefinition to execute queries here.</p>
        </div>
      )}

      {executions.length > 0 && (
        <section className="mt-6 space-y-3">
          <h2 className="text-sm font-medium text-zinc-200">Execution history ({executions.length})</h2>
          {executions.map((item) => (
            <article key={item.execution_id} className="surface-card p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <p className="text-xs font-medium text-zinc-200">{item.query}</p>
                  <p className="mt-1 text-[10px] text-zinc-500">
                    v{item.agent_version} · KB {item.knowledge_base_id} · contract {item.contract_valid ? 'valid' : 'violations detected'}
                  </p>
                </div>
                <span className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-[9px] ${
                  item.status === 'PROVIDER_ERROR'
                    ? 'border-red-400/30 text-red-200'
                    : item.refused
                      ? 'border-amber-400/30 text-amber-200'
                      : 'border-emerald-400/30 text-emerald-200'
                }`}>
                  {item.refused ? <ShieldAlert size={11} /> : <CheckCircle2 size={11} />}
                  {item.status}
                </span>
              </div>

              <div className="mt-3 rounded-lg border border-line bg-black/15 p-3.5">
                <p className="whitespace-pre-wrap text-xs leading-5 text-zinc-200">
                  {item.answer || item.error_message || '(no output)'}
                </p>
              </div>

              {item.citations.length > 0 && (
                <div className="mt-3">
                  <p className="text-[10px] uppercase tracking-wide text-zinc-500">Verified citations ({item.citations.length})</p>
                  <ul className="mt-1.5 space-y-1.5">
                    {item.citations.map((cit) => (
                      <li key={`${cit.document_id}-${cit.chunk_id}`} className="rounded border border-cyan-400/15 bg-cyan-400/[0.02] p-2 text-[10px] text-zinc-400">
                        <span className="font-medium text-cyan-200">{cit.document_name}</span>
                        {cit.page_number !== null && ` · p. ${cit.page_number}`}
                        {cit.row_number !== null && ` · row ${cit.row_number}`}
                        {cit.paragraph_index !== null && ` · para ${cit.paragraph_index}`}
                        <span className="ml-2 font-mono text-[9px] text-zinc-600">{cit.chunk_id}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {item.contract_violations.length > 0 && (
                <p className="mt-2 text-[10px] text-amber-200">
                  Contract violations: {item.contract_violations.join(' ')}
                </p>
              )}
              {item.unavailable_capabilities.length > 0 && (
                <p className="mt-2 text-[10px] text-zinc-500">
                  Unavailable capabilities reported: {item.unavailable_capabilities.join(', ')}
                </p>
              )}
            </article>
          ))}
        </section>
      )}
    </div>
  )
}
