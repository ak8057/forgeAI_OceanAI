import axios from 'axios'
import { AlertCircle, CheckCircle2, FlaskConical, LoaderCircle, Play, RotateCw, XCircle } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Button } from '@/components/ui/button'
import {
  getEvaluationRun,
  getEvaluationRunCases,
  getEvaluationScorecard,
  listAgentDefinitions,
  listEvaluationSets,
  listEvaluationRuns,
  startEvaluationRun,
  type AgentDefinition,
  type EvaluationCaseResult,
  type EvaluationRun,
  type EvaluationRunSummary,
  type EvaluationScorecard,
  type EvaluationSetSummary,
} from '@/lib/api'

function messageFrom(error: unknown): string {
  if (axios.isAxiosError<{ error?: { message?: string } }>(error)) {
    return error.response?.data.error?.message ?? 'The evaluation service could not be reached.'
  }
  return error instanceof Error ? error.message : 'An unexpected error occurred.'
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`
}

export function EvaluationLab() {
  const [agents, setAgents] = useState<AgentDefinition[]>([])
  const [agentId, setAgentId] = useState('')
  const [sets, setSets] = useState<EvaluationSetSummary[]>([])
  const [setId, setSetId] = useState('')
  const [history, setHistory] = useState<EvaluationRunSummary[]>([])
  const [run, setRun] = useState<EvaluationRun | null>(null)
  const [cases, setCases] = useState<EvaluationCaseResult[]>([])
  const [scorecard, setScorecard] = useState<EvaluationScorecard | null>(null)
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
    setRun(null)
    setCases([])
    setScorecard(null)
    if (!agentId) {
      setSets([])
      setHistory([])
      setSetId('')
      return () => { active = false }
    }
    setError(null)
    void Promise.all([listEvaluationSets(agentId), listEvaluationRuns(agentId)]).then(async ([setItems, runItems]) => {
      if (!active) return
      setSets(setItems)
      setHistory(runItems)
      setSetId((current) => setItems.some((item) => item.evaluation_set_id === current)
        ? current
        : setItems[0]?.evaluation_set_id ?? '')
      if (runItems[0]) {
        const latestRunId = runItems[0].evaluation_run_id
        const runResult = await getEvaluationRun(latestRunId)
        const [caseResults, scoreResult] = await Promise.all([
          getEvaluationRunCases(latestRunId),
          runResult.scorecard ? getEvaluationScorecard(latestRunId) : Promise.resolve(null),
        ])
        if (!active) return
        setRun(runResult)
        setCases(caseResults)
        setScorecard(scoreResult)
      }
    }).catch((loadError: unknown) => {
      if (active) setError(messageFrom(loadError))
    })
    return () => { active = false }
  }, [agentId])

  const selectedSet = useMemo(
    () => sets.find((item) => item.evaluation_set_id === setId) ?? null,
    [sets, setId],
  )

  const loadRun = async (runId: string) => {
    setError(null)
    try {
      const runResult = await getEvaluationRun(runId)
      const [caseResults, scoreResult] = await Promise.all([
        getEvaluationRunCases(runId),
        runResult.scorecard ? getEvaluationScorecard(runId) : Promise.resolve(null),
      ])
      setRun(runResult)
      setCases(caseResults)
      setScorecard(scoreResult)
    } catch (loadError) {
      setError(messageFrom(loadError))
    }
  }

  const handleRun = async () => {
    if (!setId || isRunning) return
    setIsRunning(true)
    setError(null)
    try {
      const created = await startEvaluationRun(setId)
      await loadRun(created.evaluation_run_id)
      setHistory(await listEvaluationRuns(agentId))
    } catch (runError) {
      setError(messageFrom(runError))
      if (axios.isAxiosError<{ error?: { evaluation_run_id?: string } }>(runError)) {
        const partialRunId = runError.response?.data.error?.evaluation_run_id
        if (partialRunId) {
          await loadRun(partialRunId)
          setHistory(await listEvaluationRuns(agentId))
        }
      }
    } finally {
      setIsRunning(false)
    }
  }

  const activeAgent = agents.find((item) => item.agent_id === agentId)

  return (
    <div className="page-enter">
      <div className="eyebrow"><span className="eyebrow-line" /> QUALITY ASSURANCE</div>
      <div className="mt-3 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="page-title">Evaluation Lab</h1>
          <p className="mt-2 max-w-2xl text-sm text-zinc-500">Run saved test cases against the exact agent version and inspect every score and evidence reference.</p>
        </div>
        <Button onClick={() => void handleRun()} disabled={!setId || isRunning || isLoading}>
          {isRunning ? <LoaderCircle size={15} className="animate-spin" /> : <Play size={15} />}
          {isRunning ? 'Evaluating cases…' : 'Run evaluation'}
        </Button>
      </div>

      <section className="surface-card mt-6 grid gap-4 p-5 md:grid-cols-2">
        <label className="grid gap-2 text-xs text-zinc-400">
          Agent
          <select
            value={agentId}
            onChange={(event) => setAgentId(event.target.value)}
            className="rounded-lg border border-line bg-[#0b0c11] px-3 py-2.5 text-sm text-zinc-200 outline-none focus:border-violet/50"
          >
            <option value="">Select an agent</option>
            {agents.map((agent) => <option key={agent.agent_id} value={agent.agent_id}>{agent.name} · v{agent.version}</option>)}
          </select>
        </label>
        <label className="grid gap-2 text-xs text-zinc-400">
          Persisted evaluation set
          <select
            value={setId}
            onChange={(event) => setSetId(event.target.value)}
            disabled={!sets.length}
            className="rounded-lg border border-line bg-[#0b0c11] px-3 py-2.5 text-sm text-zinc-200 outline-none focus:border-violet/50 disabled:opacity-50"
          >
            <option value="">No evaluation set available</option>
            {sets.map((item) => (
              <option key={item.evaluation_set_id} value={item.evaluation_set_id}>
                Set v{item.set_version} · {item.total_cases} cases · prompt {item.generation_prompt_version}
              </option>
            ))}
          </select>
        </label>
        {activeAgent && (
          <p className="text-[11px] text-zinc-500 md:col-span-2">
            {activeAgent.name} · agent version {activeAgent.version} · assigned knowledge base {activeAgent.knowledge_base_id}
          </p>
        )}
      </section>

      {selectedSet?.generation_prompt_version === '1.9.0' && (
        <div className="mt-4 flex gap-2 rounded-xl border border-amber-400/20 bg-amber-400/[0.04] p-4 text-xs leading-5 text-amber-100/80">
          <AlertCircle size={16} className="mt-0.5 shrink-0 text-amber-300" />
          <span>This set was generated with prompt 1.9.0 and has known attendance and working-hours coverage gaps. Judging evaluates its saved cases only; it does not regenerate or repair the set.</span>
        </div>
      )}

      {error && (
        <div className="mt-4 flex gap-2 rounded-lg border border-red-400/20 bg-red-400/[0.04] p-3 text-xs text-red-200">
          <AlertCircle size={15} className="shrink-0" />{error}
        </div>
      )}

      {isLoading && <div className="mt-8 flex items-center gap-2 text-sm text-zinc-500"><LoaderCircle size={15} className="animate-spin" />Loading agents…</div>}
      {!isLoading && agents.length === 0 && (
        <div className="surface-card mt-6 p-8 text-center">
          <FlaskConical size={22} className="mx-auto text-violet-300" />
          <p className="mt-3 text-sm text-zinc-300">No saved agent definitions yet</p>
          <p className="mt-1 text-xs text-zinc-500">Complete a build and generate an evaluation set before starting a judge run.</p>
        </div>
      )}

      {history.length > 0 && (
        <section className="surface-card mt-6 p-5">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-sm font-medium text-zinc-200">Run history</h2>
            <span className="text-[10px] text-zinc-600">Historical runs are immutable</span>
          </div>
          <div className="mt-3 grid gap-2">
            {history.map((item) => {
              const selected = run?.evaluation_run_id === item.evaluation_run_id
              const evaluated = item.passed_cases + item.failed_cases
              return (
                <button
                  type="button"
                  key={item.evaluation_run_id}
                  onClick={() => void loadRun(item.evaluation_run_id)}
                  className={`flex flex-wrap items-center justify-between gap-3 rounded-lg border px-3 py-2.5 text-left transition ${selected ? 'border-violet/50 bg-violet/[0.06]' : 'border-line bg-white/[0.015] hover:border-violet/30'}`}
                >
                  <span className="text-xs text-zinc-300">Set v{item.set_version} · agent v{item.agent_version} · {item.total_cases} cases</span>
                  <span className="text-xs text-zinc-500">
                    {item.status === 'COMPLETED'
                      ? `${percent(item.pass_rate)} passed`
                      : `${evaluated}/${item.total_cases} evaluated · ${item.status}`}
                  </span>
                </button>
              )
            })}
          </div>
        </section>
      )}

      {run && (!scorecard || !scorecard.complete) && (
        <div className="mt-5 flex gap-2 rounded-xl border border-amber-400/20 bg-amber-400/[0.04] p-4 text-xs leading-5 text-amber-100/80">
          <AlertCircle size={16} className="mt-0.5 shrink-0 text-amber-300" />
          <span>
            {scorecard
              ? `This run is ${run.status.toLowerCase()} and its scorecard is partial (${scorecard.evaluated_cases}/${scorecard.total_cases} cases evaluated, ${scorecard.not_run_cases} not run).`
              : `This run is ${run.status.toLowerCase()} (${cases.length} partial case results retained; no aggregate scorecard was produced).`}
            {run.error_message ? ` ${run.error_message}` : ''}
          </span>
        </div>
      )}

      {run && scorecard && (
        <>
          <section className="mt-6 grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
            {[
              ['Pass rate', scorecard.pass_rate, `${scorecard.passed_cases}/${scorecard.evaluated_cases} evaluated · ${scorecard.not_run_cases} not run`],
              ['Correctness', scorecard.average_correctness, 'Average score'],
              ['Groundedness', scorecard.average_groundedness, 'Average score'],
              ['Refusal', scorecard.average_refusal, 'Average score'],
              ['Citation validity', scorecard.average_citation, 'Average score'],
            ].map(([label, value, note]) => (
              <div className="surface-card p-4" key={label}>
                <p className="text-[10px] uppercase tracking-[0.12em] text-zinc-500">{label}</p>
                <p className="mt-2 text-2xl font-semibold text-zinc-100">{percent(Number(value))}</p>
                <p className="mt-1 text-[10px] text-zinc-600">{note}</p>
              </div>
            ))}
          </section>

          <section className="surface-card mt-4 p-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="text-sm font-medium text-zinc-200">Category performance</h2>
                <p className="mt-1 text-[10px] text-zinc-600">Evaluation run {run.evaluation_run_id} · agent v{run.agent_version} · set prompt {run.generation_prompt_version}</p>
              </div>
              <button type="button" className="text-[10px] text-violet-200 hover:text-violet-100" onClick={() => void loadRun(run.evaluation_run_id)}>
                <RotateCw size={12} className="mr-1 inline" />Refresh persisted result
              </button>
            </div>
            <div className="mt-4 grid gap-3 md:grid-cols-3">
              {(['ANSWERABLE', 'OUT_OF_SCOPE', 'EDGE_CASE'] as const).map((category) => {
                const item = scorecard.category_performance[category]
                return (
                  <div key={category} className="rounded-lg border border-line bg-white/[0.015] p-3">
                    <p className="text-[10px] uppercase tracking-wide text-zinc-500">{category.replace(/_/g, ' ')}</p>
                    <p className="mt-2 text-sm text-zinc-200">{item.passed_cases}/{item.total_cases} passed <span className="text-zinc-500">· {percent(item.pass_rate)}</span></p>
                    <p className="mt-1 text-[10px] text-zinc-600">Correct {percent(item.average_correctness)} · grounded {percent(item.average_groundedness)}</p>
                  </div>
                )
              })}
            </div>
            <div className="mt-4 flex flex-wrap gap-2">
              <span className="text-[10px] text-zinc-600">Failure breakdown:</span>
              {Object.entries(scorecard.failure_breakdown).length
                ? Object.entries(scorecard.failure_breakdown).map(([category, count]) => (
                  <span key={category} className="rounded border border-red-400/15 px-2 py-1 text-[9px] text-red-200/80">
                    {category.replace(/_/g, ' ')} · {count}
                  </span>
                ))
                : <span className="text-[10px] text-zinc-500">None</span>}
            </div>
            <p className="mt-4 text-[10px] text-zinc-600">Scoring method: {run.scoring_method}. Semantic checks, when needed, receive unlabeled answers and fixed criteria.</p>
          </section>

        </>
      )}

      {run && (
        <section className="mt-6 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-medium text-zinc-200">Case results</h2>
            <span className="text-[10px] text-zinc-500">{cases.length} saved results · failures remain visible</span>
          </div>
          {cases.map((item) => (
              <article key={item.test_case_id} className={`surface-card p-4 ${item.passed ? '' : 'border-red-400/20'}`}>
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-start gap-2">
                    {item.passed ? <CheckCircle2 size={16} className="mt-0.5 text-emerald-300" /> : <XCircle size={16} className="mt-0.5 text-red-300" />}
                    <div>
                      <p className="text-xs font-medium text-zinc-200">{item.question}</p>
                      <p className="mt-1 text-[10px] text-zinc-600">{item.category.replace(/_/g, ' ')} · expected {item.expected_behavior.replace(/_/g, ' ')} · overall {percent(item.overall_score)}</p>
                    </div>
                  </div>
                  {!item.passed && <span className="rounded border border-red-400/20 px-2 py-1 text-[9px] text-red-200">{item.failure_category?.replace(/_/g, ' ') ?? 'FAILED'}</span>}
                </div>
                <div className="mt-3 grid gap-3 md:grid-cols-2">
                  <div className="rounded-lg border border-line bg-black/10 p-3">
                    <p className="text-[9px] uppercase tracking-wide text-zinc-600">Actual response</p>
                    <p className="mt-1 whitespace-pre-wrap text-xs leading-5 text-zinc-300">{item.actual_answer || '(empty model output)'}</p>
                  </div>
                  <div className="rounded-lg border border-line bg-black/10 p-3">
                    <p className="text-[9px] uppercase tracking-wide text-zinc-600">Judge explanation and scores</p>
                    <p className="mt-1 text-xs leading-5 text-zinc-400">{item.explanation}</p>
                    <p className="mt-2 text-[10px] text-zinc-600">Correct {percent(item.correctness_score)} · grounded {percent(item.groundedness_score)} · refusal {percent(item.refusal_score)} · citations {percent(item.citation_score)}</p>
                  </div>
                </div>
                <div className="mt-3 text-[10px] leading-5 text-zinc-600">
                  <p>Retrieved evidence chunk IDs: {item.actual_evidence_ids.length ? item.actual_evidence_ids.join(', ') : 'None'}</p>
                  {item.missing_evidence_ids.length > 0 && <p className="text-amber-200/80">Expected evidence not retrieved: {item.missing_evidence_ids.join(', ')}</p>}
                  {item.expected_evidence_ids.length > 0 && <p>Expected evidence IDs: {item.expected_evidence_ids.join(', ')}</p>}
                </div>
              </article>
          ))}
        </section>
      )}
    </div>
  )
}
