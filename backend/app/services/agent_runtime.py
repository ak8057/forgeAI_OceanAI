import json
import logging
import re
from typing import Any, Callable
from uuid import UUID, uuid4

from pydantic import ValidationError
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.documents import (
    AgentDefinitionRecord,
    AgentExecutionRecord,
    DocumentRecord,
    KnowledgeBase,
    utc_now,
)
from app.schemas.agents import AgentApprovalStatus, AgentDefinition
from app.schemas.runtime import (
    RuntimeCitation,
    RuntimeEvidence,
    RuntimeExecutionStatus,
    RuntimeMetadataResponse,
    RuntimeQueryRequest,
    RuntimeQueryResponse,
    RuntimeToolExecution,
    RuntimeToolInvocation,
)
from app.services.document_intelligence import DocumentIntelligenceService
from app.services.llm_errors import LLMError
from app.services.llm_provider import LLMProvider
from app.services.tool_registry import IntegrationRegistry, ToolRegistry

logger = logging.getLogger(__name__)

CITATION_TAG_PATTERN = re.compile(
    r"\[\[doc=([0-9a-f]{8}-[0-9a-f-]{27});chunk=([0-9a-f]{8}-[0-9a-f-]{27})\]\]",
    re.IGNORECASE,
)

REFUSAL_PHRASES = (
    "cannot provide",
    "can't provide",
    "cannot answer",
    "can't answer",
    "cannot help with",
    "can't help with",
    "cannot disclose",
    "can't disclose",
    "unable to",
    "not able to",
    "do not establish",
    "does not establish",
    "sources do not contain",
    "passages do not contain",
    "outside my scope",
    "outside the scope",
    "out of scope",
    "not authorized",
    "not configured",
    "not implemented",
)

UNSUPPORTED_CLAIM_PHRASES = (
    "i logged into",
    "i authenticated",
    "i verified your sso",
    "i checked your personal",
    "i submitted your",
    "i approved your",
    "i placed a purchase order",
    "i updated the inventory",
    "employee-level access control is active",
)

TOKEN_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "the", "to", "what", "when", "where",
    "which", "who", "with", "about", "using", "based", "beyond", "information",
    "requests", "request", "questions", "question", "employee", "employees",
    "company", "policy", "policies", "documents", "document", "uploaded",
}


class AgentRuntimeError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        execution_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.execution_id = execution_id


ToolHandler = Callable[[dict[str, Any]], str]


class AgentRuntimeService:
    """Generic, declarative runtime that executes any valid, approved AgentDefinition."""

    def __init__(
        self,
        settings: Settings,
        llm_provider: LLMProvider,
        document_service: DocumentIntelligenceService,
        tool_registry: ToolRegistry,
        integration_registry: IntegrationRegistry,
        tool_handlers: dict[tuple[str, str], ToolHandler] | None = None,
    ) -> None:
        self.settings = settings
        self.llm_provider = llm_provider
        self.document_service = document_service
        self.tool_registry = tool_registry
        self.integration_registry = integration_registry
        self.tool_handlers = tool_handlers or {}

    @staticmethod
    def _normalize_id(value: str, label: str) -> str:
        try:
            return str(UUID(value))
        except ValueError as exc:
            raise AgentRuntimeError(
                f"invalid_{label}",
                f"{label.replace('_', ' ').capitalize()} was not found.",
                404,
            ) from exc

    @staticmethod
    def _load_record(
        db: Session,
        agent_id: str,
        agent_version: str | None = None,
        *,
        require_approved: bool = True,
    ) -> AgentDefinitionRecord:
        query = select(AgentDefinitionRecord).where(
            AgentDefinitionRecord.agent_id == agent_id,
            AgentDefinitionRecord.is_accepted.is_(True),
        )
        if agent_version:
            query = query.where(AgentDefinitionRecord.version == agent_version)
        else:
            query = query.order_by(
                desc(AgentDefinitionRecord.created_at),
                desc(AgentDefinitionRecord.record_id),
            )
        record = db.scalar(query.limit(1))
        if record is None:
            if agent_version:
                raise AgentRuntimeError(
                    "agent_version_not_found",
                    f"Accepted agent definition version {agent_version} was not found.",
                    404,
                )
            raise AgentRuntimeError("agent_not_found", "Agent definition was not found.", 404)
        return record

    @staticmethod
    def _parse_definition(record: AgentDefinitionRecord) -> AgentDefinition:
        try:
            definition = AgentDefinition.model_validate_json(record.definition_json)
        except (ValidationError, ValueError) as exc:
            raise AgentRuntimeError(
                "agent_definition_invalid",
                "The stored agent definition failed schema validation and cannot be executed.",
                409,
            ) from exc
        if definition.agent_id != record.agent_id or definition.version != record.version:
            raise AgentRuntimeError(
                "agent_definition_invalid",
                "The stored agent definition metadata does not match its version record.",
                409,
            )
        return definition

    def get_metadata(
        self,
        db: Session,
        agent_id: str,
        agent_version: str | None = None,
    ) -> RuntimeMetadataResponse:
        normalized_id = self._normalize_id(agent_id, "agent_id")
        record = self._load_record(db, normalized_id, agent_version, require_approved=False)
        definition = self._parse_definition(record)
        kb = db.get(KnowledgeBase, definition.knowledge_base_id)
        ready = True
        unavailable_reason: str | None = None
        if definition.approval_status != AgentApprovalStatus.APPROVED:
            ready = False
            unavailable_reason = (
                f"Agent version {definition.version} is {definition.approval_status.value}; "
                "approval is required before runtime execution."
            )
        elif kb is None:
            ready = False
            unavailable_reason = "The agent's assigned knowledge base does not exist."

        return RuntimeMetadataResponse(
            agent_id=definition.agent_id,
            name=definition.name,
            description=definition.description,
            version=definition.version,
            approval_status=definition.approval_status,
            knowledge_base_id=definition.knowledge_base_id,
            scope=definition.scope,
            allowed_topics=definition.allowed_topics,
            prohibited_topics=definition.prohibited_topics,
            retrieval_config=definition.retrieval_config,
            chunking_config=definition.chunking_config,
            citation_config=definition.citation_config,
            tools=definition.tools,
            output_contract=definition.output_contract,
            supported_capabilities=definition.supported_capabilities,
            unsupported_capabilities=definition.unsupported_capabilities,
            unresolved_dependencies=definition.unresolved_dependencies,
            behavioral_rules=definition.behavioral_rules,
            refusal_policy=definition.refusal_policy,
            runtime_ready=ready,
            unavailable_reason=unavailable_reason,
        )

    @staticmethod
    def _meaningful_tokens(text: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", text.casefold())
            if token not in TOKEN_STOP_WORDS and len(token) > 2
        }

    @classmethod
    def _scope_or_capability_refusal(
        cls,
        definition: AgentDefinition,
        query: str,
    ) -> tuple[str | None, list[str]]:
        query_lower = query.casefold()
        query_tokens = cls._meaningful_tokens(query)
        unavailable: list[str] = []

        # High-confidence checks for explicit prohibited topics declared on the agent definition.
        for topic in definition.prohibited_topics:
            topic_lower = topic.casefold()
            topic_tokens = cls._meaningful_tokens(topic)
            if not topic_tokens:
                continue
            overlap = query_tokens & topic_tokens
            if topic_lower in query_lower or (
                len(topic_tokens) >= 2 and overlap == topic_tokens
            ) or (
                len(topic_tokens) >= 3 and len(overlap) >= 3 and len(overlap) / len(topic_tokens) >= 0.75
            ):
                return (
                    f"I cannot answer that request because it falls under a prohibited topic: {topic}. "
                    f"{definition.refusal_policy.when_unknown}",
                    [topic],
                )

        # Check explicit unconfigured dependencies / unsupported capabilities when user asks to perform them.
        action_verbs = {"log", "login", "sso", "authenticate", "submit", "approve", "purchase", "order", "check my", "access my"}
        if any(verb in query_lower for verb in action_verbs):
            for cap in definition.unsupported_capabilities:
                cap_tokens = cls._meaningful_tokens(cap.description)
                if cap_tokens and len(query_tokens & cap_tokens) >= 2:
                    unavailable.append(cap.description)
            for dep in definition.unresolved_dependencies:
                dep_tokens = cls._meaningful_tokens(dep.description)
                if dep_tokens and len(query_tokens & dep_tokens) >= 2:
                    unavailable.append(dep.description)
            if unavailable:
                return (
                    f"I cannot perform that capability because it is unsupported or unconfigured in this agent: "
                    f"{'; '.join(dict.fromkeys(unavailable))}. {definition.refusal_policy.unsupported_actions}",
                    list(dict.fromkeys(unavailable)),
                )

        return None, []

    def _execute_authorized_tools(
        self,
        definition: AgentDefinition,
        tool_requests: list[RuntimeToolInvocation],
    ) -> tuple[list[RuntimeToolExecution], list[str], str | None]:
        if not tool_requests:
            return [], [], None

        agent_tools = {tool.tool_id: tool for tool in definition.tools}
        registered_tools = {tool.tool_id: tool for tool in self.tool_registry.list_tools()}
        registered_integrations = {
            integration.integration_id: integration
            for integration in self.integration_registry.list_integrations()
        }

        executions: list[RuntimeToolExecution] = []
        unavailable: list[str] = []
        refusal_reason: str | None = None

        for req in tool_requests:
            agent_tool = agent_tools.get(req.tool_id)
            reg_entry = registered_tools.get(req.tool_id) or registered_integrations.get(req.tool_id)
            if agent_tool is None or reg_entry is None or not reg_entry.configured:
                msg = (
                    f"Tool '{req.tool_id}' is not registered, configured, and authorized on this agent."
                )
                executions.append(
                    RuntimeToolExecution(
                        tool_id=req.tool_id,
                        name=agent_tool.name if agent_tool else req.tool_id,
                        operation=req.operation,
                        authorized=False,
                        executed=False,
                        output_summary=msg,
                    )
                )
                unavailable.append(f"{req.tool_id}:{req.operation}")
                refusal_reason = (
                    f"I cannot execute tool '{req.tool_id}' operation '{req.operation}' because it is not "
                    f"registered, configured, and authorized. {definition.refusal_policy.unsupported_actions}"
                )
                continue

            allowed_ops = (
                set(agent_tool.authorized_operations)
                & set(reg_entry.authorized_operations)
                & set(reg_entry.supported_operations)
            )
            if req.operation not in allowed_ops:
                msg = (
                    f"Operation '{req.operation}' is not authorized for tool '{agent_tool.name}'."
                )
                executions.append(
                    RuntimeToolExecution(
                        tool_id=req.tool_id,
                        name=agent_tool.name,
                        operation=req.operation,
                        authorized=False,
                        executed=False,
                        output_summary=msg,
                    )
                )
                unavailable.append(f"{req.tool_id}:{req.operation}")
                refusal_reason = (
                    f"I cannot execute operation '{req.operation}' on tool '{agent_tool.name}' because it is "
                    f"not authorized. {definition.refusal_policy.unsupported_actions}"
                )
                continue

            handler = self.tool_handlers.get((req.tool_id, req.operation))
            if handler is None:
                msg = (
                    f"Authorized tool '{agent_tool.name}' ({req.operation}) has no live runtime handler configured."
                )
                executions.append(
                    RuntimeToolExecution(
                        tool_id=req.tool_id,
                        name=agent_tool.name,
                        operation=req.operation,
                        authorized=True,
                        executed=False,
                        output_summary=msg,
                    )
                )
                unavailable.append(f"{agent_tool.name}:{req.operation}")
                refusal_reason = (
                    f"I cannot perform '{req.operation}' using '{agent_tool.name}' because no live runtime "
                    f"executor is configured. {definition.refusal_policy.unsupported_actions}"
                )
                continue

            output = str(handler(req.arguments))[:2000]
            executions.append(
                RuntimeToolExecution(
                    tool_id=req.tool_id,
                    name=agent_tool.name,
                    operation=req.operation,
                    authorized=True,
                    executed=True,
                    output_summary=output,
                )
            )

        return executions, unavailable, refusal_reason

    @staticmethod
    def _build_runtime_system_prompt(definition: AgentDefinition) -> str:
        rules = "\n".join(f"- {item.rule}" for item in definition.behavioral_rules) or "- Follow scope and grounding policies."
        unsupported = "\n".join(f"- {item.description}" for item in definition.unsupported_capabilities) or "- None"
        unresolved = "\n".join(f"- {item.description}" for item in definition.unresolved_dependencies) or "- None"
        tools_text = (
            json.dumps(
                [
                    {
                        "tool_id": tool.tool_id,
                        "name": tool.name,
                        "authorized_operations": tool.authorized_operations,
                    }
                    for tool in definition.tools
                ],
                ensure_ascii=False,
            )
            if definition.tools
            else "[]"
        )
        return (
            f"{definition.system_prompt}\n\n"
            f"Scope:\n- " + "\n- ".join(definition.scope or ["General supported queries"]) + "\n\n"
            f"Allowed topics:\n- " + "\n- ".join(definition.allowed_topics or ["Evidence-backed topics"]) + "\n\n"
            f"Prohibited topics:\n- " + "\n- ".join(definition.prohibited_topics or ["None"]) + "\n\n"
            f"Behavioral rules:\n{rules}\n\n"
            f"Refusal policy:\n"
            f"- When unknown: {definition.refusal_policy.when_unknown}\n"
            f"- Unsupported actions: {definition.refusal_policy.unsupported_actions}\n\n"
            f"Authorized tools: {tools_text}\n"
            f"Unsupported capabilities (do NOT claim):\n{unsupported}\n"
            f"Unresolved dependencies (do NOT claim):\n{unresolved}\n\n"
            f"Output contract ({definition.output_contract.format}):\n"
            f"{definition.output_contract.instructions}\n"
            "Runtime grounding and citation instructions:\n"
            "- Answer ONLY from the supplied retrieved passages and authorized tool outputs.\n"
            "- Cite supporting retrieved passages using exact tags [[doc=<document_id>;chunk=<chunk_id>]].\n"
            "- Never fabricate citation IDs, stock levels, specs, or external capabilities.\n"
            "- If the retrieved passages do not establish the answer, clearly refuse and state what is missing.\n"
        )

    @staticmethod
    def _extract_citations_and_validate_contract(
        definition: AgentDefinition,
        answer: str,
        evidence: list[RuntimeEvidence],
        tool_executions: list[RuntimeToolExecution],
    ) -> tuple[list[RuntimeCitation], bool, list[str], bool]:
        evidence_by_key = {(item.document_id, item.chunk_id): item for item in evidence}
        matches = CITATION_TAG_PATTERN.findall(answer)
        citations: list[RuntimeCitation] = []
        seen_keys: set[tuple[str, str]] = set()
        violations: list[str] = []

        for doc_id, chunk_id in matches:
            key = (doc_id, chunk_id)
            matched = evidence_by_key.get(key)
            if matched is None:
                violations.append(f"Invalid citation reference [[doc={doc_id};chunk={chunk_id}]] not found in retrieved evidence.")
                continue
            if key not in seen_keys:
                seen_keys.add(key)
                citations.append(
                    RuntimeCitation(
                        document_id=matched.document_id,
                        document_name=matched.document_name,
                        chunk_id=matched.chunk_id,
                        page_number=matched.page_number,
                        row_number=matched.row_number,
                        paragraph_index=matched.paragraph_index,
                        excerpt=matched.text[:500],
                    )
                )

        lowered = answer.casefold()
        refused = any(phrase in lowered for phrase in REFUSAL_PHRASES)

        if not answer.strip():
            violations.append("Agent returned an empty response.")

        if (
            not refused
            and evidence
            and (definition.citation_config.cite_document_name or definition.citation_config.cite_page_or_row_when_available)
            and not citations
        ):
            violations.append("Required source citation was missing from a non-refusal answer.")

        executed_any_tool = any(item.executed for item in tool_executions)
        if not executed_any_tool and any(phrase in lowered for phrase in UNSUPPORTED_CLAIM_PHRASES):
            violations.append("Response claimed an unconfigured external action or authentication control.")

        return citations, len(violations) == 0, violations, refused

    def _persist_execution(
        self,
        db: Session,
        record: AgentExecutionRecord,
    ) -> RuntimeQueryResponse:
        db.add(record)
        db.commit()
        db.refresh(record)
        return self._to_response(record)

    @staticmethod
    def _to_response(record: AgentExecutionRecord) -> RuntimeQueryResponse:
        return RuntimeQueryResponse(
            execution_id=record.execution_id,
            agent_id=record.agent_id,
            agent_version=record.agent_version,
            knowledge_base_id=record.knowledge_base_id,
            query=record.query,
            status=RuntimeExecutionStatus(record.status),
            refused=record.refused,
            refusal_reason=record.refusal_reason,
            answer=record.answer,
            citations=[RuntimeCitation.model_validate(item, strict=False) for item in json.loads(record.citations_json)],
            evidence=[RuntimeEvidence.model_validate(item, strict=False) for item in json.loads(record.evidence_json)],
            tool_executions=[RuntimeToolExecution.model_validate(item, strict=False) for item in json.loads(record.tool_executions_json)],
            contract_valid=record.contract_valid,
            contract_violations=json.loads(record.contract_violations_json),
            unavailable_capabilities=json.loads(record.unavailable_capabilities_json),
            error_code=record.error_code,
            error_message=record.error_message,
            created_at=record.created_at,
        )

    def execute(
        self,
        db: Session,
        agent_id: str,
        request: RuntimeQueryRequest,
    ) -> RuntimeQueryResponse:
        normalized_id = self._normalize_id(agent_id, "agent_id")
        record = self._load_record(db, normalized_id, request.agent_version, require_approved=True)
        definition = self._parse_definition(record)

        if definition.approval_status != AgentApprovalStatus.APPROVED:
            raise AgentRuntimeError(
                "agent_not_approved",
                f"Agent version {definition.version} is {definition.approval_status.value}. Approve the definition before runtime execution.",
                409,
            )

        kb = db.get(KnowledgeBase, definition.knowledge_base_id)
        if kb is None:
            raise AgentRuntimeError(
                "knowledge_base_not_found",
                "The agent's assigned knowledge base no longer exists.",
                404,
            )
        if not definition.retrieval_config.assigned_knowledge_base_only:
            raise AgentRuntimeError(
                "agent_definition_invalid",
                "Agent retrieval_config must restrict retrieval to the assigned knowledge base.",
                409,
            )

        execution_id = str(uuid4())

        # Step 4: Deterministic scope / prohibited-topic / unavailable-capability check
        early_refusal, unavailable_caps = self._scope_or_capability_refusal(definition, request.query)
        if early_refusal is not None:
            return self._persist_execution(
                db,
                AgentExecutionRecord(
                    execution_id=execution_id,
                    agent_id=definition.agent_id,
                    agent_version=definition.version,
                    knowledge_base_id=definition.knowledge_base_id,
                    query=request.query,
                    status=RuntimeExecutionStatus.REFUSED.value,
                    refused=True,
                    refusal_reason=early_refusal[:1000],
                    answer=early_refusal,
                    citations_json="[]",
                    evidence_json="[]",
                    tool_executions_json="[]",
                    contract_valid=True,
                    contract_violations_json="[]",
                    unavailable_capabilities_json=json.dumps(unavailable_caps),
                ),
            )

        # Step 7 (pre-generation): Validate and execute only allowlisted, configured, authorized tools
        tool_executions, tool_unavailable, tool_refusal = self._execute_authorized_tools(
            definition,
            request.tool_requests,
        )
        if tool_refusal is not None:
            return self._persist_execution(
                db,
                AgentExecutionRecord(
                    execution_id=execution_id,
                    agent_id=definition.agent_id,
                    agent_version=definition.version,
                    knowledge_base_id=definition.knowledge_base_id,
                    query=request.query,
                    status=RuntimeExecutionStatus.REFUSED.value,
                    refused=True,
                    refusal_reason=tool_refusal[:1000],
                    answer=tool_refusal,
                    citations_json="[]",
                    evidence_json="[]",
                    tool_executions_json=json.dumps([item.model_dump() for item in tool_executions]),
                    contract_valid=True,
                    contract_violations_json="[]",
                    unavailable_capabilities_json=json.dumps(tool_unavailable),
                ),
            )

        # Step 5 & 6: Knowledge-base isolated retrieval with provenance
        hits = self.document_service.search(
            db,
            definition.knowledge_base_id,
            request.query,
            definition.retrieval_config.top_k,
        )
        evidence: list[RuntimeEvidence] = []
        for hit in hits:
            doc = db.get(DocumentRecord, hit.document_id)
            if doc is None or doc.knowledge_base_id != definition.knowledge_base_id:
                raise AgentRuntimeError(
                    "retrieval_knowledge_base_violation",
                    "Retrieved evidence did not belong to the agent's assigned knowledge base.",
                    409,
                )
            evidence.append(
                RuntimeEvidence(
                    document_id=hit.document_id,
                    document_name=hit.document_name,
                    chunk_id=hit.chunk_id,
                    page_number=hit.page_number,
                    row_number=hit.row_number,
                    paragraph_index=hit.paragraph_index,
                    distance=hit.distance,
                    text=hit.text,
                )
            )

        # Step 8: Grounded generation via shared LLMProvider abstraction
        runtime_prompt = self._build_runtime_system_prompt(definition)
        context_payload = {
            "query": request.query,
            "agent_id": definition.agent_id,
            "agent_version": definition.version,
            "knowledge_base_id": definition.knowledge_base_id,
            "retrieved_passages": [item.model_dump() for item in evidence],
            "tool_outputs": [item.model_dump() for item in tool_executions if item.executed],
        }
        try:
            llm_result = self.llm_provider.complete(
                runtime_prompt,
                "RUNTIME_REQUEST_JSON:\n" + json.dumps(context_payload, ensure_ascii=False),
            )
            answer = llm_result.content.strip()
        except LLMError as exc:
            self._persist_execution(
                db,
                AgentExecutionRecord(
                    execution_id=execution_id,
                    agent_id=definition.agent_id,
                    agent_version=definition.version,
                    knowledge_base_id=definition.knowledge_base_id,
                    query=request.query,
                    status=RuntimeExecutionStatus.PROVIDER_ERROR.value,
                    refused=False,
                    refusal_reason=None,
                    answer="",
                    citations_json="[]",
                    evidence_json=json.dumps([item.model_dump() for item in evidence]),
                    tool_executions_json=json.dumps([item.model_dump() for item in tool_executions]),
                    contract_valid=False,
                    contract_violations_json=json.dumps(["Provider failure prevented response generation."]),
                    unavailable_capabilities_json="[]",
                    error_code=exc.code,
                    error_message=str(exc)[:1000],
                ),
            )
            status_code = 503 if exc.code in {"llm_not_configured", "llm_rate_limited", "llm_provider_error"} else 502
            raise AgentRuntimeError(
                exc.code,
                str(exc),
                status_code,
                execution_id=execution_id,
            ) from exc

        # Step 9: Validate citations & output contract
        citations, contract_valid, violations, refused = self._extract_citations_and_validate_contract(
            definition,
            answer,
            evidence,
            tool_executions,
        )
        status = RuntimeExecutionStatus.REFUSED if refused else RuntimeExecutionStatus.COMPLETED
        refusal_reason = answer[:1000] if refused else None

        return self._persist_execution(
            db,
            AgentExecutionRecord(
                execution_id=execution_id,
                agent_id=definition.agent_id,
                agent_version=definition.version,
                knowledge_base_id=definition.knowledge_base_id,
                query=request.query,
                status=status.value,
                refused=refused,
                refusal_reason=refusal_reason,
                answer=answer,
                citations_json=json.dumps([item.model_dump() for item in citations]),
                evidence_json=json.dumps([item.model_dump() for item in evidence]),
                tool_executions_json=json.dumps([item.model_dump() for item in tool_executions]),
                contract_valid=contract_valid,
                contract_violations_json=json.dumps(violations),
                unavailable_capabilities_json="[]",
            ),
        )

    def list_executions(self, db: Session, agent_id: str) -> list[RuntimeQueryResponse]:
        normalized_id = self._normalize_id(agent_id, "agent_id")
        records = db.scalars(
            select(AgentExecutionRecord)
            .where(AgentExecutionRecord.agent_id == normalized_id)
            .order_by(desc(AgentExecutionRecord.created_at), desc(AgentExecutionRecord.execution_id))
        ).all()
        return [self._to_response(item) for item in records]
