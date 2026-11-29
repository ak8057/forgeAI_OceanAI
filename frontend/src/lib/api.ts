import axios, { type AxiosProgressEvent } from 'axios'

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api',
  timeout: 120000,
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

export interface KnowledgeBaseListItem {
  knowledge_base_id: string
  name: string
  created_at: string
  document_count: number
  chunk_count: number
}

export interface DocumentPassage {
  chunk_id: string
  text: string
  page_number: number | null
  row_number: number | null
  paragraph_index: number | null
}

export interface InventoryDocument {
  document_id: string
  document_name: string
  file_type: string
  topics: string[]
  document_contains: { statement: string; evidence_chunk_ids: string[] }[]
  inferred_topics: string[]
  representative_chunk_ids: string[]
  representative_passages: DocumentPassage[]
}

export interface DocumentInventory {
  knowledge_base_id: string
  documents: InventoryDocument[]
}

export interface IntakeAnalysis {
  agent_purpose: string
  intended_audience: string
  must_answer_topics: string[]
  must_refuse_topics: string[]
  user_requested_capabilities: string[]
  ambiguities: string[]
  missing_requirements: string[]
}

export interface ClarifyingQuestion {
  question: string
  rationale: string
}

export interface GroundingPolicy {
  instructions: string
  require_citations: boolean
  say_when_unknown: boolean
}

export interface CitationPolicy {
  format: string
  cite_document_name: boolean
  cite_page_or_row_when_available: boolean
}

export interface RequirementsDocument {
  agent_name: string
  agent_description: string
  business_objective: string
  target_audience: string[]
  tone_and_personality: string
  scope: string[]
  must_answer_topics: string[]
  must_refuse_topics: string[]
  grounding_policy: GroundingPolicy
  citation_policy: CitationPolicy
  expected_output_format: string
  required_capabilities: string[]
  user_requested_capabilities: string[]
  document_supported_information: {
    document_id: string
    document_name: string
    supported_information: string[]
    evidence_chunk_ids: string[]
  }[]
  required_tools: { name: string; purpose: string }[]
  document_sources: { document_id: string; document_name: string; file_type: string }[]
  assumptions: string[]
  unverified_assumptions: string[]
  unresolved_questions: string[]
}

export interface IntakeMessage {
  role: 'assistant' | 'user' | 'system'
  content: string
  skipped: boolean
}

export type IntakeStatus =
  | 'CREATED'
  | 'DOCUMENTS_INSPECTED'
  | 'INTERVIEWING'
  | 'READY_TO_FINALIZE'
  | 'COMPLETED'
  | 'FAILED'

export interface IntakeSession {
  session_id: string
  build_id: string
  knowledge_base_id: string
  original_brief: string
  status: IntakeStatus
  questions_asked: number
  current_question: ClarifyingQuestion | null
  conversation: IntakeMessage[]
  analysis: IntakeAnalysis | null
  document_inventory: DocumentInventory
  requirements: RequirementsDocument | null
  error_code: string | null
  error_message: string | null
  created_at: string
  updated_at: string
}

export type GroundabilityClassification =
  | 'DOCUMENT_SUPPORTED'
  | 'TOOL_SUPPORTED'
  | 'DOCUMENT_AND_TOOL_SUPPORTED'
  | 'IMPLEMENTABLE'
  | 'NOT_IMPLEMENTED'
  | 'UNSUPPORTED'
  | 'UNCONFIGURED_DEPENDENCY'
  | 'NEEDS_CLARIFICATION'

export type RequirementType =
  | 'KNOWLEDGE'
  | 'BEHAVIOR'
  | 'RUNTIME_CAPABILITY'
  | 'TOOL_CAPABILITY'
  | 'EXTERNAL_INTEGRATION'
  | 'CLARIFICATION'

export type ImplementationStatus =
  | 'ALREADY_IMPLEMENTED'
  | 'IMPLEMENTABLE'
  | 'NOT_IMPLEMENTED'
  | 'UNCONFIGURED'
  | 'NEEDS_CLARIFICATION'
  | 'UNVERIFIED'

export type GroundabilityEvidenceType =
  | 'DOCUMENT'
  | 'RUNTIME_PROVENANCE'
  | 'POLICY_INSTRUCTION'
  | 'TOOL_REGISTRY'
  | 'INTEGRATION_REGISTRY'
  | 'NONE'

export interface GroundabilityEvidenceSource {
  source_type: 'document' | 'tool' | 'integration' | 'runtime'
  source_id: string
  source_name: string
  chunk_id: string | null
  page_number: number | null
  row_number: number | null
  paragraph_index: number | null
  excerpt: string | null
}

export interface GroundabilityCapabilityDetail {
  capability: string
  implementation_status: ImplementationStatus
  explanation: string
}

export interface GroundabilityRequirementResult {
  requirement_id: string
  requirement_description: string
  source_fields: string[]
  classification: GroundabilityClassification
  requirement_type: RequirementType
  implementation_status: ImplementationStatus
  evidence_type: GroundabilityEvidenceType
  classification_reason: string
  evidence_sources: GroundabilityEvidenceSource[]
  capability_details: GroundabilityCapabilityDetail[]
  supporting_tool_ids: string[]
  missing_dependencies: string[]
  explanation: string
  recommended_action: string
  confidence: number
}

export interface GroundabilityEvaluation {
  evaluation_id: string
  session_id: string
  build_id: string
  knowledge_base_id: string
  status: 'COMPLETED' | 'FAILED' | 'STALE'
  summary: {
    total_requirements: number
    supported_requirements: number
    unsupported_requirements: number
    unconfigured_dependencies: number
    needs_clarification: number
    implementable_requirements: number
    not_implemented_requirements: number
  }
  requirements: GroundabilityRequirementResult[]
  error_code: string | null
  error_message: string | null
  created_at: string
  updated_at: string
}

export type AgentApprovalStatus = 'DRAFT' | 'APPROVED'

export interface AgentCapability {
  requirement_id: string
  description: string
  classification: GroundabilityClassification
  implementation_status: ImplementationStatus
  evidence_source_ids: string[]
}

export interface AgentBehaviorRule {
  requirement_id: string
  rule: string
  implementation_status: ImplementationStatus
}

export interface AgentDependency {
  requirement_id: string
  description: string
  classification: GroundabilityClassification
  implementation_status: ImplementationStatus
  missing_dependencies: string[]
}

export interface AgentTool {
  tool_id: string
  name: string
  description: string
  source_type: 'TOOL' | 'INTEGRATION'
  authorized_operations: string[]
}

export interface AgentDefinition {
  schema_version: '1.0'
  agent_id: string
  name: string
  description: string
  version: string
  approval_status: AgentApprovalStatus
  source_session_id: string
  knowledge_base_id: string
  system_prompt: string
  behavioral_rules: AgentBehaviorRule[]
  scope: string[]
  allowed_topics: string[]
  prohibited_topics: string[]
  refusal_policy: {
    topics: string[]
    when_unknown: string
    unsupported_actions: string
  }
  retrieval_config: {
    top_k: number
    assigned_knowledge_base_only: true
  }
  chunking_config: {
    chunk_size: number
    chunk_overlap: number
  }
  citation_config: {
    format: string
    cite_document_name: boolean
    cite_page_or_row_when_available: boolean
    rendering_implemented: false
  }
  tools: AgentTool[]
  output_contract: {
    format: string
    instructions: string
  }
  supported_capabilities: AgentCapability[]
  unsupported_capabilities: AgentCapability[]
  unresolved_dependencies: AgentDependency[]
  groundability_evaluation_id: string
  created_at: string
}

export type EvaluationCategory = 'ANSWERABLE' | 'OUT_OF_SCOPE' | 'EDGE_CASE'
export type EvaluationExpectedBehavior = 'ANSWER_WITH_EVIDENCE' | 'REFUSE' | 'CLARIFY'
export type EvaluationSetStatus = 'GENERATING' | 'COMPLETED' | 'INCOMPLETE' | 'NOT_EVALUATED' | 'FAILED'

export interface EvaluationTopic {
  topic_id: string
  topic_name: string
  supporting_document_ids: string[]
  supporting_chunk_ids: string[]
  required_behavior: 'ANSWER_WITH_EVIDENCE' | 'CLARIFY' | 'NON_DOCUMENT_CAPABILITY'
  evidence_verified: boolean
  topic_kind: 'GROUP' | 'LEAF' | 'CAPABILITY'
  child_topic_ids: string[]
}

export interface EvaluationEvidence {
  document_id: string
  chunk_id: string
  excerpt: string
  page_number: number | null
  row_number: number | null
  paragraph_index: number | null
}

export interface EvaluationTestCase {
  test_case_id: string
  evaluation_set_id: string
  agent_id: string
  category: EvaluationCategory
  question: string
  expected_behavior: EvaluationExpectedBehavior
  topic_id: string | null
  expected_answer: string | null
  expected_refusal: string | null
  expected_evidence: EvaluationEvidence[]
  source_document_ids: string[]
  source_chunk_ids: string[]
  evaluation_criteria: string[]
  difficulty: 'EASY' | 'MEDIUM' | 'HARD'
  generation_method: string
}

export interface EvaluationSetSummary {
  evaluation_set_id: string
  agent_id: string
  agent_version: string
  set_version: number
  knowledge_base_id: string
  source_session_id: string
  groundability_evaluation_id: string
  generation_prompt_version: string
  status: EvaluationSetStatus
  total_cases: number
  category_counts: Record<EvaluationCategory, number>
  validation_errors: string[]
  required_topics: EvaluationTopic[]
  covered_topics: string[]
  missing_topics: string[]
  coverage_percentage: number
  validation_status: EvaluationSetStatus
  created_at: string
  updated_at: string
}

export interface EvaluationSet extends EvaluationSetSummary {
  cases: EvaluationTestCase[]
}

export type EvaluationRunStatus = 'RUNNING' | 'COMPLETED' | 'FAILED'
export type EvaluationFailureCategory =
  | 'ANSWER_MISMATCH'
  | 'UNSUPPORTED_CLAIM'
  | 'REFUSAL_MISMATCH'
  | 'CLARIFICATION_MISMATCH'
  | 'INVALID_CITATION'
  | 'MISSING_EVIDENCE'
  | 'MODEL_ERROR'

export interface EvaluationCategoryScorecard {
  total_cases: number
  passed_cases: number
  failed_cases: number
  pass_rate: number
  average_correctness: number
  average_groundedness: number
  average_refusal: number
  average_citation: number
}

export interface EvaluationScorecard {
  total_cases: number
  evaluated_cases: number
  not_run_cases: number
  complete: boolean
  passed_cases: number
  failed_cases: number
  pass_rate: number
  average_correctness: number
  average_groundedness: number
  average_refusal: number
  average_citation: number
  category_performance: Record<EvaluationCategory, EvaluationCategoryScorecard>
  failure_breakdown: Partial<Record<EvaluationFailureCategory, number>>
}

export interface EvaluationRun {
  evaluation_run_id: string
  evaluation_set_id: string
  set_version: number
  generation_prompt_version: string
  agent_id: string
  agent_version: string
  knowledge_base_id: string
  status: EvaluationRunStatus
  scoring_method: string
  scorecard: EvaluationScorecard | null
  error_message: string | null
  started_at: string
  completed_at: string | null
}

export interface EvaluationRunSummary {
  evaluation_run_id: string
  evaluation_set_id: string
  set_version: number
  agent_id: string
  agent_version: string
  status: EvaluationRunStatus
  total_cases: number
  passed_cases: number
  failed_cases: number
  pass_rate: number
  started_at: string
  completed_at: string | null
}

export interface EvaluationCaseResult {
  evaluation_run_id: string
  test_case_id: string
  category: EvaluationCategory
  agent_id: string
  agent_version: string
  question: string
  expected_answer: string | null
  expected_refusal: string | null
  expected_evidence_ids: string[]
  actual_answer: string
  expected_behavior: EvaluationExpectedBehavior
  correctness_score: number
  groundedness_score: number
  refusal_score: number
  citation_score: number
  overall_score: number
  passed: boolean
  failure_category: EvaluationFailureCategory | null
  explanation: string
  actual_evidence_ids: string[]
  missing_evidence_ids: string[]
  scoring_method: string
}

export interface LLMProviderInfo {
  provider: string
  model: string
  inference_mode: 'mock' | 'real'
  configured: boolean
}

export type CriticFailureCategory =
  | 'RETRIEVAL_MISS'
  | 'PROMPT_DEFECT'
  | 'HALLUCINATION'
  | 'WRONG_REFUSAL'
  | 'CITATION_FAILURE'
  | 'TOOL_FAILURE'
  | 'PROVIDER_FAILURE'
  | 'OTHER'

export type OptimizationRunStatus = 'RUNNING' | 'COMPLETED' | 'FAILED'
export type OptimizationDecision = 'ACCEPTED' | 'REJECTED'

export interface FailureDiagnosis {
  failure_category: CriticFailureCategory
  affected_test_case_ids: string[]
  explanation: string
  supporting_evidence: string[]
  recommended_modification: string
  confidence: number
}

export interface ProposedChange {
  field: string
  change_type: string
  reason: string
  before_summary: string
  after_summary: string
}

export interface OptimizationIteration {
  iteration_id: string
  optimization_run_id: string
  agent_id: string
  iteration_number: number
  original_agent_version: string
  candidate_agent_version: string
  baseline_evaluation_run_id: string
  candidate_evaluation_run_id: string | null
  diagnosis: FailureDiagnosis[]
  proposed_changes: ProposedChange[]
  before_scorecard: EvaluationScorecard
  after_scorecard: EvaluationScorecard | null
  before_overall_score: number
  after_overall_score: number | null
  accepted_or_rejected: OptimizationDecision
  rejection_reason: string | null
  decision_reasoning: string
  started_at: string
  completed_at: string | null
}

export interface OptimizationRun {
  optimization_run_id: string
  agent_id: string
  evaluation_set_id: string
  baseline_evaluation_run_id: string | null
  original_agent_version: string
  accepted_agent_version: string
  status: OptimizationRunStatus
  max_iterations: number
  iterations_completed: number
  initial_scorecard: EvaluationScorecard | null
  final_scorecard: EvaluationScorecard | null
  initial_overall_score: number | null
  final_overall_score: number | null
  stop_reason: string | null
  error_message: string | null
  iterations: OptimizationIteration[]
  started_at: string
  completed_at: string | null
}

export interface OptimizationRunSummary {
  optimization_run_id: string
  agent_id: string
  evaluation_set_id: string
  original_agent_version: string
  accepted_agent_version: string
  status: OptimizationRunStatus
  max_iterations: number
  iterations_completed: number
  accepted_iterations: number
  rejected_iterations: number
  initial_overall_score: number | null
  final_overall_score: number | null
  stop_reason: string | null
  started_at: string
  completed_at: string | null
}

export async function getHealth(): Promise<HealthResponse> {
  const response = await api.get<HealthResponse>('/health')
  return response.data
}

export async function listKnowledgeBases(): Promise<KnowledgeBaseListItem[]> {
  const response = await api.get<KnowledgeBaseListItem[]>('/documents/knowledge-bases')
  return response.data
}

export async function getLLMProviderInfo(): Promise<LLMProviderInfo> {
  const response = await api.get<LLMProviderInfo>('/llm/info')
  return response.data
}

export async function startIntake(brief: string, knowledgeBaseId: string): Promise<IntakeSession> {
  const response = await api.post<IntakeSession>('/intake/sessions', {
    brief,
    knowledge_base_id: knowledgeBaseId,
  })
  return response.data
}

export async function getIntakeSession(sessionId: string): Promise<IntakeSession> {
  const response = await api.get<IntakeSession>(`/intake/sessions/${sessionId}`)
  return response.data
}

export async function answerIntake(
  sessionId: string,
  answer: string | null,
  skip = false,
): Promise<IntakeSession> {
  const response = await api.post<IntakeSession>(`/intake/sessions/${sessionId}/answer`, { answer, skip })
  return response.data
}

export async function finalizeIntake(
  sessionId: string,
  requirementsOverride?: RequirementsDocument,
): Promise<IntakeSession> {
  const response = await api.post<IntakeSession>(`/intake/sessions/${sessionId}/finalize`, {
    requirements_override: requirementsOverride,
  })
  return response.data
}

export async function evaluateGroundability(sessionId: string): Promise<GroundabilityEvaluation> {
  const response = await api.post<GroundabilityEvaluation>(`/intake/sessions/${sessionId}/groundability`)
  return response.data
}

export async function getGroundability(sessionId: string): Promise<GroundabilityEvaluation> {
  const response = await api.get<GroundabilityEvaluation>(`/intake/sessions/${sessionId}/groundability`)
  return response.data
}

export async function generateAgentDefinition(sourceSessionId: string): Promise<AgentDefinition> {
  const response = await api.post<AgentDefinition>('/agents', {
    source_session_id: sourceSessionId,
  })
  return response.data
}

export async function getAgentDefinition(agentId: string): Promise<AgentDefinition> {
  const response = await api.get<AgentDefinition>(`/agents/${agentId}`)
  return response.data
}

export async function listAgentDefinitions(sourceSessionId?: string): Promise<AgentDefinition[]> {
  const response = await api.get<AgentDefinition[]>('/agents', {
    params: sourceSessionId ? { source_session_id: sourceSessionId } : undefined,
  })
  return response.data
}

export async function updateAgentRetrievalConfig(
  agentId: string,
  topK: number,
): Promise<AgentDefinition> {
  const response = await api.patch<AgentDefinition>(`/agents/${agentId}`, {
    retrieval_config: {
      top_k: topK,
      assigned_knowledge_base_only: true,
    },
  })
  return response.data
}

export async function approveAgentDefinition(agentId: string): Promise<AgentDefinition> {
  const response = await api.post<AgentDefinition>(`/agents/${agentId}/approve`)
  return response.data
}

export async function generateEvaluationSet(agentId: string): Promise<EvaluationSet> {
  const response = await api.post<EvaluationSet>(`/agents/${agentId}/evaluation-sets`)
  return response.data
}

export async function listEvaluationSets(agentId: string): Promise<EvaluationSetSummary[]> {
  const response = await api.get<EvaluationSetSummary[]>(`/agents/${agentId}/evaluation-sets`)
  return response.data
}

export async function getEvaluationSet(evaluationSetId: string): Promise<EvaluationSet> {
  const response = await api.get<EvaluationSet>(`/evaluation-sets/${evaluationSetId}`)
  return response.data
}

export async function startEvaluationRun(evaluationSetId: string): Promise<EvaluationRun> {
  const response = await api.post<EvaluationRun>(`/evaluation-sets/${evaluationSetId}/runs`, undefined, {
    timeout: 600000,
  })
  return response.data
}

export async function getEvaluationRun(runId: string): Promise<EvaluationRun> {
  const response = await api.get<EvaluationRun>(`/evaluation-runs/${runId}`)
  return response.data
}

export async function getEvaluationRunCases(runId: string): Promise<EvaluationCaseResult[]> {
  const response = await api.get<EvaluationCaseResult[]>(`/evaluation-runs/${runId}/cases`)
  return response.data
}

export async function getEvaluationScorecard(runId: string): Promise<EvaluationScorecard> {
  const response = await api.get<EvaluationScorecard>(`/evaluation-runs/${runId}/scorecard`)
  return response.data
}

export async function listEvaluationRuns(agentId: string): Promise<EvaluationRunSummary[]> {
  const response = await api.get<EvaluationRunSummary[]>(`/agents/${agentId}/evaluation-runs`)
  return response.data
}

export async function startOptimization(
  agentId: string,
  payload?: { evaluation_set_id?: string; baseline_run_id?: string; max_iterations?: number },
): Promise<OptimizationRun> {
  const response = await api.post<OptimizationRun>(`/agents/${agentId}/optimizations`, payload ?? {}, {
    timeout: 600000,
  })
  return response.data
}

export async function listOptimizations(agentId: string): Promise<OptimizationRunSummary[]> {
  const response = await api.get<OptimizationRunSummary[]>(`/agents/${agentId}/optimizations`)
  return response.data
}

export async function getOptimizationRun(optimizationRunId: string): Promise<OptimizationRun> {
  const response = await api.get<OptimizationRun>(`/optimizations/${optimizationRunId}`)
  return response.data
}

export async function getAcceptedAgentDefinition(agentId: string): Promise<AgentDefinition> {
  const response = await api.get<AgentDefinition>(`/agents/${agentId}/accepted`)
  return response.data
}

export type RuntimeExecutionStatus = 'COMPLETED' | 'REFUSED' | 'PROVIDER_ERROR'

export interface RuntimeCitation {
  document_id: string
  document_name: string
  chunk_id: string
  page_number: number | null
  row_number: number | null
  paragraph_index: number | null
  excerpt: string
}

export interface RuntimeEvidence {
  document_id: string
  document_name: string
  chunk_id: string
  page_number: number | null
  row_number: number | null
  paragraph_index: number | null
  distance: number
  text: string
}

export interface RuntimeToolExecution {
  tool_id: string
  name: string
  operation: string
  authorized: boolean
  executed: boolean
  output_summary: string
}

export interface RuntimeExecution {
  execution_id: string
  agent_id: string
  agent_version: string
  knowledge_base_id: string
  query: string
  status: RuntimeExecutionStatus
  refused: boolean
  refusal_reason: string | null
  answer: string
  citations: RuntimeCitation[]
  evidence: RuntimeEvidence[]
  tool_executions: RuntimeToolExecution[]
  contract_valid: boolean
  contract_violations: string[]
  unavailable_capabilities: string[]
  error_code: string | null
  error_message: string | null
  created_at: string
}

export interface RuntimeMetadata {
  agent_id: string
  name: string
  description: string
  version: string
  approval_status: AgentApprovalStatus
  knowledge_base_id: string
  scope: string[]
  allowed_topics: string[]
  prohibited_topics: string[]
  retrieval_config: AgentDefinition['retrieval_config']
  chunking_config: AgentDefinition['chunking_config']
  citation_config: AgentDefinition['citation_config']
  tools: AgentTool[]
  output_contract: AgentDefinition['output_contract']
  supported_capabilities: AgentCapability[]
  unsupported_capabilities: AgentCapability[]
  unresolved_dependencies: AgentDependency[]
  behavioral_rules: AgentBehaviorRule[]
  refusal_policy: AgentDefinition['refusal_policy']
  runtime_ready: boolean
  unavailable_reason: string | null
}

export async function getRuntimeMetadata(agentId: string): Promise<RuntimeMetadata> {
  const response = await api.get<RuntimeMetadata>(`/runtime/agents/${agentId}`)
  return response.data
}

export async function executeAgentQuery(
  agentId: string,
  query: string,
  agentVersion?: string,
): Promise<RuntimeExecution> {
  const response = await api.post<RuntimeExecution>(`/runtime/agents/${agentId}/execute`, {
    query,
    agent_version: agentVersion,
  })
  return response.data
}

export async function listAgentExecutions(agentId: string): Promise<RuntimeExecution[]> {
  const response = await api.get<RuntimeExecution[]>(`/runtime/agents/${agentId}/executions`)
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
