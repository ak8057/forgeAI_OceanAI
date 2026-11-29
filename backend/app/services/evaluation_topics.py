import re
from collections import defaultdict
from typing import Any

from app.schemas.evaluations import (
    EvaluationTopic,
    EvaluationTopicBehavior,
    EvaluationTopicKind,
)

TOPIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Leave carry-forward", re.compile(r"\bcarr(?:y|ied)[\s-]*forward\b", re.IGNORECASE)),
    ("Planned leave request procedure", re.compile(r"\bplanned\b.*\bleave\b|\bleave request\b", re.IGNORECASE)),
    ("Annual leave entitlement", re.compile(r"\bannual leave\b", re.IGNORECASE)),
    ("Sick leave documentation procedure", re.compile(r"\bmedical certificate\b", re.IGNORECASE)),
    ("Sick leave entitlement", re.compile(r"\bsick leave\b", re.IGNORECASE)),
    ("Attendance procedures", re.compile(r"\battendance\b", re.IGNORECASE)),
    (
        "Working hours and standard work week",
        re.compile(r"\bworking hours?\b|\boffice hours?\b|\bwork week\b|\bweekdays\b|\blunch break\b", re.IGNORECASE),
    ),
    ("Parental leave not specified", re.compile(r"\bdoes not define\b.*\b(?:maternity|parental|paternity|adoption)\b", re.IGNORECASE)),
    ("Reimbursement during leave not addressed", re.compile(r"\bdoes not state\b.*\breimbursement\b.*\bleave\b", re.IGNORECASE)),
    ("Topics not specified in the employee handbook", re.compile(r"\bdoes not specify\b|\btopics not covered\b", re.IGNORECASE)),
    ("Public holiday calendar", re.compile(r"\bpublic holidays?\b|\bholiday calendar\b", re.IGNORECASE)),
    ("Respectful workplace conduct", re.compile(r"\bharassment\b|\bdiscrimination\b|\bretaliation\b", re.IGNORECASE)),
    ("Handbook ownership and questions", re.compile(r"\bowns this handbook\b|\bcontact hr\b", re.IGNORECASE)),
    (
        "Required receipts and reimbursement documentation",
        re.compile(r"\b(itemi[sz]ed )?receipts?\b|\bbusiness purpose\b|\bsupporting evidence\b", re.IGNORECASE),
    ),
    (
        "Expense limits and travel authorization",
        re.compile(
            r"\bexpense\b.*\b(?:limits?|authorization|rate schedule)\b"
            r"|\bapplicable limits?\b.*\btravel authorization\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Expense reimbursement timing",
        re.compile(r"\breimbursed\b.*\b(?:payment cycle|monthly)\b", re.IGNORECASE),
    ),
    (
        "Expense submission deadlines",
        re.compile(r"\b(?:expense|reimbursement|claim)\b.*\b(?:within|by|deadline|days?)\b", re.IGNORECASE),
    ),
    (
        "Expense eligibility and exclusions",
        re.compile(r"\bnon-reimbursable\b|\bnot reimbursable\b|\bexpense exclusions?\b", re.IGNORECASE),
    ),
    (
        "Expense reimbursement",
        re.compile(r"\bexpense\b|\breimbursement\b|\bclaim\b", re.IGNORECASE),
    ),
)

TOPIC_STOP_WORDS = {
    "a", "about", "after", "all", "an", "and", "any", "are", "as", "at", "be", "by",
    "covered", "documents", "for", "from", "general", "how", "in", "information", "is",
    "it", "of", "on", "or", "policy", "the", "this", "to", "uploaded", "using", "what",
    "with",
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.casefold())
        if token not in TOPIC_STOP_WORDS and len(token) > 1
    }


def _topic_name(text: str) -> str:
    for name, pattern in TOPIC_PATTERNS:
        if pattern.search(text):
            return name
    cleaned = re.sub(r"\s+", " ", text).strip().rstrip(".")
    return cleaned[:120] or "Supported policy information"


def _topic_id(name: str, prefix: str = "topic") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
    return f"{prefix}-{slug}"[:120]


def _statement_supported(statement: str, chunk_text: str) -> bool:
    statement_terms = _tokens(statement)
    if not statement_terms:
        return statement.casefold().strip() in chunk_text.casefold()
    common = statement_terms & _tokens(chunk_text)
    threshold = max(2, int(len(statement_terms) * 0.3))
    return len(common) >= min(threshold, len(statement_terms))


def _sentence_candidates(chunk_text: str) -> list[str]:
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", chunk_text) if sentence.strip()]


def build_topic_specification(
    requirements: dict[str, Any],
    source_documents: list[dict[str, str]],
    chunks_by_id: dict[str, dict[str, Any]],
) -> list[EvaluationTopic]:
    documents_by_id = {document["document_id"]: document for document in source_documents}
    topic_support: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"document_ids": set(), "chunk_ids": set()}
    )
    topic_candidates: dict[str, str] = {}
    topic_statements: dict[str, set[str]] = defaultdict(set)

    def add_support(name: str, document_id: str, chunk_id: str, statement: str) -> None:
        topic_id = _topic_id(name)
        topic_candidates.setdefault(topic_id, name)
        if document_id not in documents_by_id or chunk_id not in chunks_by_id:
            return
        chunk = chunks_by_id[chunk_id]
        if str(chunk["document_id"]) != document_id or not _statement_supported(statement, str(chunk["text"])):
            return
        topic_support[topic_id]["document_ids"].add(document_id)
        topic_support[topic_id]["chunk_ids"].add(chunk_id)
        topic_statements[topic_id].add(statement)

    support_information = requirements.get("document_supported_information", [])
    if isinstance(support_information, list):
        for support in support_information:
            if not isinstance(support, dict):
                continue
            document_id = support.get("document_id")
            information = support.get("supported_information", [])
            evidence_ids = support.get("evidence_chunk_ids", [])
            if not isinstance(document_id, str) or not isinstance(information, list):
                continue
            candidate_ids = [
                chunk_id
                for chunk_id in evidence_ids
                if isinstance(chunk_id, str)
                and chunk_id in chunks_by_id
                and str(chunks_by_id[chunk_id]["document_id"]) == document_id
            ] if isinstance(evidence_ids, list) else []
            if not candidate_ids:
                candidate_ids = [
                    chunk_id
                    for chunk_id, chunk in chunks_by_id.items()
                    if str(chunk["document_id"]) == document_id
                ]
            for statement in information:
                if not isinstance(statement, str) or not statement.strip():
                    continue
                name = _topic_name(statement)
                topic_candidates.setdefault(_topic_id(name), name)
                for chunk_id in candidate_ids:
                    add_support(name, document_id, chunk_id, statement)

    # Source text also supplies deterministic subtopics when the saved requirements are broad.
    for chunk_id, chunk in chunks_by_id.items():
        document_id = str(chunk["document_id"])
        for sentence in _sentence_candidates(str(chunk["text"])):
            name = _topic_name(sentence)
            if any(pattern.search(sentence) for _, pattern in TOPIC_PATTERNS):
                add_support(name, document_id, chunk_id, sentence)

    topics: dict[str, EvaluationTopic] = {}
    for topic_id, name in topic_candidates.items():
        support = topic_support[topic_id]
        verified = bool(support["chunk_ids"])
        topics[topic_id] = EvaluationTopic(
            topic_id=topic_id,
            topic_name=name,
            supporting_document_ids=sorted(support["document_ids"]),
            supporting_chunk_ids=sorted(support["chunk_ids"]),
            required_behavior=(
                EvaluationTopicBehavior.ANSWER_WITH_EVIDENCE
                if verified
                else EvaluationTopicBehavior.CLARIFY
            ),
            evidence_verified=verified,
            topic_kind=EvaluationTopicKind.LEAF,
            child_topic_ids=[],
        )

    parent_topics: list[EvaluationTopic] = []
    must_answer_topics = requirements.get("must_answer_topics", [])
    if isinstance(must_answer_topics, list):
        for raw_name in must_answer_topics:
            if not isinstance(raw_name, str) or not raw_name.strip():
                continue
            parent_id = _topic_id(raw_name, "requirement")
            raw_tokens = _tokens(raw_name)
            children = [
                topic
                for topic in topics.values()
                if topic.evidence_verified and raw_tokens & _tokens(topic.topic_name)
            ]
            if not children:
                parent_topics.append(
                    EvaluationTopic(
                        topic_id=parent_id,
                        topic_name=raw_name.strip(),
                        supporting_document_ids=[],
                        supporting_chunk_ids=[],
                        required_behavior=EvaluationTopicBehavior.NON_DOCUMENT_CAPABILITY,
                        evidence_verified=False,
                        topic_kind=EvaluationTopicKind.CAPABILITY,
                        child_topic_ids=[],
                    )
                )
                continue
            parent_topics.append(
                EvaluationTopic(
                    topic_id=parent_id,
                    topic_name=raw_name.strip(),
                    supporting_document_ids=sorted({
                        document_id
                        for topic in children
                        for document_id in topic.supporting_document_ids
                    }),
                    supporting_chunk_ids=sorted({
                        chunk_id
                        for topic in children
                        for chunk_id in topic.supporting_chunk_ids
                    }),
                    required_behavior=EvaluationTopicBehavior.ANSWER_WITH_EVIDENCE,
                    evidence_verified=True,
                    topic_kind=EvaluationTopicKind.GROUP,
                    child_topic_ids=sorted(topic.topic_id for topic in children),
                )
            )

    return [*sorted(topics.values(), key=lambda item: item.topic_id), *parent_topics]


def coverage_for_cases(
    topics: list[EvaluationTopic],
    cases: list[Any],
) -> tuple[list[str], list[str], float]:
    leaf_topics = [
        topic for topic in topics
        if topic.topic_kind == EvaluationTopicKind.LEAF and topic.evidence_verified
    ]
    covered = {
        topic.topic_id
        for topic in leaf_topics
        if any(
            case.topic_id == topic.topic_id
            and case.category.value == "ANSWERABLE"
            and case.expected_behavior.value == "ANSWER_WITH_EVIDENCE"
            and {
                item.chunk_id for item in case.expected_evidence
            }.issubset(set(topic.supporting_chunk_ids))
            for case in cases
        )
    }
    required_ids = sorted(topic.topic_id for topic in leaf_topics)
    covered_ids = sorted(covered)
    missing_ids = sorted(set(required_ids) - covered)
    percentage = 100.0 if not required_ids else round(len(covered_ids) * 100 / len(required_ids), 2)

    for topic in topics:
        if topic.topic_kind == EvaluationTopicKind.GROUP and topic.child_topic_ids:
            child_ids = set(topic.child_topic_ids)
            if child_ids.issubset(covered):
                covered.add(topic.topic_id)
    return sorted(covered), missing_ids, percentage
