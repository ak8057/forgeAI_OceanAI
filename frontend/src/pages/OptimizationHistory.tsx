import axios from 'axios'
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  History,
  LoaderCircle,
  Sparkles,
  XCircle,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { Button } from '@/components/ui/button'
import {
  getAcceptedAgentDefinition,
  getOptimizationRun,
  listAgentDefinitions,
  listEvaluationRuns,
  listEvaluationSets,
  listOptimizations,
  startOptimization,
  type AgentDefinition,
  type EvaluationRunSummary,
  type EvaluationScorecard,
  type EvaluationSetSummary,
  type OptimizationRun,
  type OptimizationRunSummary,
} from '@/lib/api'

function messageFrom(error: unknown): string {
  if (axios.isAxiosError<{ error?: { message?: string } }>(error)) {
    return error.response?.data.error?.message ?? 'The optimization service could not be reached.'
  }
  return error instanceof Error ? error.message : 'An unexpected error occurred.'
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`
}

function overallScore(card: EvaluationScorecard): number {
  return (
    0.35 * card.average_correctness
    + 0.30 * card.average_groundedness
    + 0.20 * card.average_refusal
    + 0.15 * card.average_citation
  )
}

function deltaLabel(before: number, after: number): string {
  const diff = Math.round((after - before) * 100)
  if (diff > 0) return `+${diff}%`
  if (diff < 0) return `${diff}%`
  return '0%'
}

export function OptimizationHistory() {
  const [agents, setAgents] = useState<AgentDefinition[]>([])
  const [agentId, setAgentId] = useState('')
  const [acceptedAgent, setAcceptedAgent] = useState<AgentDefinition | null>(null)
  const [sets, setSets] = useState<EvaluationSetSummary[]>([])
  const [setId, setSetId] = useState('')
  const [evalRuns, setEvalRuns] = useState<EvaluationRunSummary[]>([])
  const [baselineRunId, setBaselineRunId] = useState('')
  const [history, setHistory] = useState<OptimizationRunSummary[]>([])
  const [selectedRun, setSelectedRun] = useState<OptimizationRun | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [isOptimizing, setIsOptimizing] = useState(false)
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
    setSelectedRun(null)
    setAcceptedAgent(null)
    if (!agentId) {
      setSets([])
      setEvalRuns([])
      setHistory([])
      setSetId('')
      setBaselineRunId('')
      return () => { active = false }
    }
    setError(null)
    void Promise.all([
      listEvaluationSets(agentId),
      listEvaluationRuns(agentId),
      listOptimizations(agentId),
      getAcceptedAgentDefinition(agentId),
    ]).then(async ([setItems, evalItems, optItems, accepted]) => {
      if (!active) return
      setSets(setItems)
      setEvalRuns(evalItems)
      setHistory(optItems)
      setAcceptedAgent(accepted)
      setSetId(setItems[0]?.evaluation_set_id ?? '')
      const completeBaseline = evalItems.find((item) => item.status === 'COMPLETED' && item.agent_version === accepted.version)
      setBaselineRunId(completeBaseline?.evaluation_run_id ?? '')
      if (optItems[0]) {
        const latest = await getOptimizationRun(optItems[0].optimization_run_id)
        if (active) setSelectedRun(latest)
      }
    }).catch((loadError: unknown) => {
      if (active) setError(messageFrom(loadError))
    })
    return () => { active = false }
  }, [agentId])

  const loadOptimization = async (runId: string) => {
    setError(null)
    try {
      setSelectedRun(await getOptimizationRun(runId))
    } catch (loadError) {
      setError(messageFrom(loadError))
    }
  }

  const handleStartOptimization = async () => {
    if (!agentId || (!setId && !baselineRunId) || isOptimizing) return
    setIsOptimizing(true)
    setError(null)
    try {
      const created = await startOptimization(agentId, {
        evaluation_set_id: setId || undefined,
        baseline_run_id: baselineRunId || undefined,
        max_iterations: 3,
      })
      setSelectedRun(created)
      const [optItems, accepted] = await Promise.all([
        listOptimizations(agentId),
        getAcceptedAgentDefinition(agentId),
      ])
      setHistory(optItems)
      setAcceptedAgent(accepted)
    } catch (runError) {
      setError(messageFrom(runError))
    } finally {
      setIsOptimizing(false)
    }
  }

  const eligibleBaselines = evalRuns.filter(
    (item) => item.status === 'COMPLETED' && (!acceptedAgent || item.agent_version === acceptedAgent.version),
  )

  return (
    <div className="page-enter">
      <div className="eyebrow"><span className="eyebrow-line" /> CRITIC · OPTIMIZER</div>
      <div className="mt-3 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="page-title">Optimization History</h1>
          <p className="mt-2 max-w-2xl text-sm text-zinc-500">
            Diagnose evaluation failures, apply bounded configuration refinements up to 3 iterations, and audit every accepted or rejected candidate.
          </p>
        </div>
        <Button onClick={() => void handleStartOptimization()} disabled={(!setId && !baselineRunId) || isOptimizing || isLoading}>
          {isOptimizing ? <LoaderCircle size={15} className="animate-spin" /> : <Sparkles size={15} />}
          {isOptimizing ? 'Optimizing…' : 'Run optimization (max 3)'}
        </Button>
      </div>

      <section className="surface-card mt-6 grid gap-4 p-5 md:grid-cols-3">
        <label className="grid gap-2 text-xs text-zinc-400">
          Agent
          <select
            value={agentId}
            onChange={(event) => setAgentId(event.target.value)}
            className="rounded-lg border border-line bg-[#0b0c11] px-3 py-2.5 text-sm text-zinc-200 outline-none focus:border-violet/50"
          >
            <option value="">Select an agent</option>
            {agents.map((agent) => (
              <option key={agent.agent_id} value={agent.agent_id}>
                {agent.name} · v{agent.version}
              </option>
            ))}
          </select>
        </label>
        <label className="grid gap-2 text-xs text-zinc-400">
          Evaluation set
          <select
            value={setId}
            onChange={(event) => setSetId(event.target.value)}
            disabled={!sets.length}
            className="rounded-lg border border-line bg-[#0b0c11] px-3 py-2.5 text-sm text-zinc-200 outline-none focus:border-violet/50 disabled:opacity-50"
          >
            <option value="">No evaluation set</option>
            {sets.map((item) => (
              <option key={item.evaluation_set_id} value={item.evaluation_set_id}>
                Set v{item.set_version} · {item.total_cases} cases
              </option>
            ))}
          </select>
        </label>
        <label className="grid gap-2 text-xs text-zinc-400">
          Completed baseline run (optional)
          <select
            value={baselineRunId}
            onChange={(event) => setBaselineRunId(event.target.value)}
            className="rounded-lg border border-line bg-[#0b0c11] px-3 py-2.5 text-sm text-zinc-200 outline-none focus:border-violet/50"
          >
            <option value="">Run fresh baseline evaluation</option>
            {eligibleBaselines.map((item) => (
              <option key={item.evaluation_run_id} value={item.evaluation_run_id}>
                Run v{item.agent_version} · {percent(item.pass_rate)} passed
              </option>
            ))}
          </select>
        </label>
        {acceptedAgent && (
          <p className="text-[11px] text-zinc-500 md:col-span-3">
            Current accepted version: <span className="text-zinc-200">v{acceptedAgent.version}</span> · KB {acceptedAgent.knowledge_base_id} · retrieval top_k {acceptedAgent.retrieval_config.top_k}
          </p>
        )}
      </section>

      {error && (
        <div className="mt-4 flex gap-2 rounded-lg border border-red-400/20 bg-red-400/[0.04] p-3 text-xs text-red-200">
          <AlertCircle size={15} className="shrink-0" />
          {error}
        </div>
      )}

      {isLoading && (
        <div className="mt-8 flex items-center gap-2 text-sm text-zinc-500">
          <LoaderCircle size={15} className="animate-spin" />
          Loading agents…
        </div>
      )}

      {!isLoading && history.length === 0 && !selectedRun && (
        <div className="surface-card mt-6 p-8 text-center">
          <History size={22} className="mx-auto text-violet-300" />
          <p className="mt-3 text-sm text-zinc-300">No optimization runs recorded yet</p>
          <p className="mt-1 text-xs text-zinc-500">
            Start an optimization run against a complete evaluation baseline to diagnose failures and test bounded agent refinements.
          </p>
        </div>
      )}

      {history.length > 0 && (
        <section className="surface-card mt-6 p-5">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-sm font-medium text-zinc-200">Optimization runs</h2>
            <span className="text-[10px] text-zinc-600">Every candidate and decision is preserved</span>
          </div>
          <div className="mt-3 grid gap-2">
            {history.map((item) => {
              const active = selectedRun?.optimization_run_id === item.optimization_run_id
              return (
                <button
                  type="button"
                  key={item.optimization_run_id}
                  onClick={() => void loadOptimization(item.optimization_run_id)}
                  className={`flex flex-wrap items-center justify-between gap-3 rounded-lg border px-3 py-2.5 text-left transition ${active ? 'border-violet/50 bg-violet/[0.06]' : 'border-line bg-white/[0.015] hover:border-violet/30'}`}
                >
                  <span className="text-xs text-zinc-300">
                    v{item.original_agent_version} → v{item.accepted_agent_version} · {item.iterations_completed}/{item.max_iterations} iterations · {item.accepted_iterations} accepted, {item.rejected_iterations} rejected
                  </span>
                  <span className="text-xs text-zinc-500">
                    {item.initial_overall_score !== null && item.final_overall_score !== null
                      ? `${percent(item.initial_overall_score)} → ${percent(item.final_overall_score)} · ${item.status}`
                      : item.status}
                  </span>
                </button>
              )
            })}
          </div>
        </section>
      )}

      {selectedRun && (
        <>
          <section className="mt-6 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <div className="surface-card p-4">
              <p className="text-[10px] uppercase tracking-[0.12em] text-zinc-500">Accepted agent version</p>
              <p className="mt-2 text-2xl font-semibold text-zinc-100">v{selectedRun.accepted_agent_version}</p>
              <p className="mt-1 text-[10px] text-zinc-600">Baseline v{selectedRun.original_agent_version}</p>
            </div>
            <div className="surface-card p-4">
              <p className="text-[10px] uppercase tracking-[0.12em] text-zinc-500">Iteration count</p>
              <p className="mt-2 text-2xl font-semibold text-zinc-100">
                {selectedRun.iterations_completed} / {selectedRun.max_iterations}
              </p>
              <p className="mt-1 text-[10px] text-zinc-600">Status: {selectedRun.status}</p>
            </div>
            <div className="surface-card p-4">
              <p className="text-[10px] uppercase tracking-[0.12em] text-zinc-500">Initial overall score</p>
              <p className="mt-2 text-2xl font-semibold text-zinc-100">
                {selectedRun.initial_overall_score !== null ? percent(selectedRun.initial_overall_score) : '—'}
              </p>
              <p className="mt-1 text-[10px] text-zinc-600">
                {selectedRun.initial_scorecard
                  ? `${selectedRun.initial_scorecard.passed_cases}/${selectedRun.initial_scorecard.total_cases} passed (${percent(selectedRun.initial_scorecard.pass_rate)})`
                  : 'Unavailable'}
              </p>
            </div>
            <div className="surface-card p-4">
              <p className="text-[10px] uppercase tracking-[0.12em] text-zinc-500">Final overall score</p>
              <p className="mt-2 text-2xl font-semibold text-zinc-100">
                {selectedRun.final_overall_score !== null ? percent(selectedRun.final_overall_score) : '—'}
              </p>
              <p className="mt-1 text-[10px] text-zinc-600">
                {selectedRun.final_scorecard
                  ? `${selectedRun.final_scorecard.passed_cases}/${selectedRun.final_scorecard.total_cases} passed (${percent(selectedRun.final_scorecard.pass_rate)})`
                  : 'Unavailable'}
              </p>
            </div>
          </section>

          {selectedRun.stop_reason && (
            <div className={`mt-4 flex gap-2 rounded-xl border p-4 text-xs leading-5 ${selectedRun.status === 'FAILED' ? 'border-red-400/20 bg-red-400/[0.04] text-red-100/80' : 'border-line bg-white/[0.02] text-zinc-300'}`}>
              <AlertCircle size={16} className="mt-0.5 shrink-0 text-zinc-400" />
              <span>{selectedRun.stop_reason}</span>
            </div>
          )}

          {selectedRun.initial_scorecard && selectedRun.final_scorecard && (
            <section className="surface-card mt-5 p-5">
              <h2 className="text-sm font-medium text-zinc-200">Initial vs. final scorecard</h2>
              <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
                {([
                  ['Pass rate', selectedRun.initial_scorecard.pass_rate, selectedRun.final_scorecard.pass_rate],
                  ['Correctness', selectedRun.initial_scorecard.average_correctness, selectedRun.final_scorecard.average_correctness],
                  ['Groundedness', selectedRun.initial_scorecard.average_groundedness, selectedRun.final_scorecard.average_groundedness],
                  ['Refusal', selectedRun.initial_scorecard.average_refusal, selectedRun.final_scorecard.average_refusal],
                  ['Citations', selectedRun.initial_scorecard.average_citation, selectedRun.final_scorecard.average_citation],
                ] as const).map(([label, before, after]) => (
                  <div key={label} className="rounded-lg border border-line bg-white/[0.015] p-3">
                    <p className="text-[10px] uppercase tracking-wide text-zinc-500">{label}</p>
                    <p className="mt-2 flex items-center gap-1.5 text-sm text-zinc-200">
                      <span>{percent(before)}</span>
                      <ArrowRight size={12} className="text-zinc-500" />
                      <span>{percent(after)}</span>
                    </p>
                    <p className="mt-1 text-[10px] text-zinc-500">Delta {deltaLabel(before, after)}</p>
                  </div>
                ))}
              </div>
            </section>
          )}

          {selectedRun.iterations.length > 0 && (
            <section className="mt-6 space-y-4">
              <h2 className="text-sm font-medium text-zinc-200">Iterations ({selectedRun.iterations.length})</h2>
              {selectedRun.iterations.map((iteration) => {
                const accepted = iteration.accepted_or_rejected === 'ACCEPTED'
                return (
                  <article
                    key={iteration.iteration_id}
                    className={`surface-card p-5 ${accepted ? 'border-emerald-400/20' : 'border-amber-400/20'}`}
                  >
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="flex items-start gap-2.5">
                        {accepted
                          ? <CheckCircle2 size={17} className="mt-0.5 text-emerald-300" />
                          : <XCircle size={17} className="mt-0.5 text-amber-300" />}
                        <div>
                          <p className="text-sm font-medium text-zinc-100">
                            Iteration {iteration.iteration_number} · v{iteration.original_agent_version} → v{iteration.candidate_agent_version}
                          </p>
                          <p className="mt-1 text-xs text-zinc-400">{iteration.decision_reasoning}</p>
                        </div>
                      </div>
                      <span className={`rounded border px-2.5 py-1 text-[10px] font-medium ${accepted ? 'border-emerald-400/30 bg-emerald-400/[0.06] text-emerald-200' : 'border-amber-400/30 bg-amber-400/[0.06] text-amber-200'}`}>
                        {iteration.accepted_or_rejected}
                      </span>
                    </div>

                    <div className="mt-4 grid gap-4 lg:grid-cols-2">
                      <div className="rounded-lg border border-line bg-black/10 p-3.5">
                        <p className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">
                          Failure classifications ({iteration.diagnosis.length})
                        </p>
                        <ul className="mt-2.5 space-y-2.5">
                          {iteration.diagnosis.map((diag, idx) => (
                            <li key={`${diag.failure_category}-${idx}`} className="rounded border border-line/70 bg-white/[0.015] p-2.5">
                              <div className="flex items-center justify-between gap-2">
                                <span className="rounded border border-red-400/20 px-1.5 py-0.5 text-[9px] text-red-200">
                                  {diag.failure_category.replace(/_/g, ' ')}
                                </span>
                                <span className="text-[10px] text-zinc-500">
                                  {diag.affected_test_case_ids.length} case(s) · {percent(diag.confidence)} conf
                                </span>
                              </div>
                              <p className="mt-1.5 text-xs text-zinc-300">{diag.explanation}</p>
                              <p className="mt-1 text-[10px] text-zinc-500">Recommended: {diag.recommended_modification}</p>
                            </li>
                          ))}
                        </ul>
                      </div>

                      <div className="rounded-lg border border-line bg-black/10 p-3.5">
                        <p className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">
                          Proposed modifications ({iteration.proposed_changes.length})
                        </p>
                        <ul className="mt-2.5 space-y-2.5">
                          {iteration.proposed_changes.map((change, idx) => (
                            <li key={`${change.field}-${idx}`} className="rounded border border-line/70 bg-white/[0.015] p-2.5">
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-mono text-[10px] text-cyan-200">{change.field}</span>
                                <span className="text-[9px] text-zinc-500">{change.change_type}</span>
                              </div>
                              <p className="mt-1 text-xs text-zinc-300">{change.reason}</p>
                              <p className="mt-1 text-[10px] text-zinc-500">
                                {change.before_summary} → {change.after_summary}
                              </p>
                            </li>
                          ))}
                        </ul>
                      </div>
                    </div>

                    {iteration.after_scorecard && (
                      <div className="mt-4 rounded-lg border border-line bg-black/10 p-3.5">
                        <p className="text-[10px] font-medium uppercase tracking-wide text-zinc-500">
                          Before / after comparison
                        </p>
                        <div className="mt-2.5 grid gap-2 sm:grid-cols-3 lg:grid-cols-6">
                          {([
                            ['Overall', overallScore(iteration.before_scorecard), overallScore(iteration.after_scorecard)],
                            ['Pass rate', iteration.before_scorecard.pass_rate, iteration.after_scorecard.pass_rate],
                            ['Correctness', iteration.before_scorecard.average_correctness, iteration.after_scorecard.average_correctness],
                            ['Groundedness', iteration.before_scorecard.average_groundedness, iteration.after_scorecard.average_groundedness],
                            ['Refusal', iteration.before_scorecard.average_refusal, iteration.after_scorecard.average_refusal],
                            ['Citations', iteration.before_scorecard.average_citation, iteration.after_scorecard.average_citation],
                          ] as const).map(([label, before, after]) => (
                            <div key={label} className="rounded border border-line/70 px-2.5 py-2">
                              <p className="text-[9px] uppercase text-zinc-500">{label}</p>
                              <p className="mt-1 text-xs text-zinc-200">
                                {percent(before)} → {percent(after)}
                              </p>
                              <p className="text-[9px] text-zinc-500">{deltaLabel(before, after)}</p>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </article>
                )
              })}
            </section>
          )}
        </>
      )}
    </div>
  )
}
