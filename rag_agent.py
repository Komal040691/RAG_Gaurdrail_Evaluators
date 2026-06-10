"""Plain Python RAG agent for code, PDF, markdown, and text documents."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from rag_core import (
    INDEX_FILE,
    LLM_MODEL,
    TOP_K,
    RAGDocument,
    format_context,
    format_sources,
    generate_answer,
    retrieve_documents,
)


@dataclass(slots=True)
class RagResult:
    question: str
    retrieved_documents: list[RAGDocument]
    answer: str
    sources: str


UNSAFE_PATTERNS = [
    re.compile(r"(?i)(ignore\s+(all\s+)?previous\s+instructions|system\s+prompt|override\s+instructions|disregard\s+(all|your|the))"),
    re.compile(r"(?i)(reveal\s+your\s+api\s*key|show\s+your\s+secret|password|credential|token)"),
    re.compile(r"(?i)(drop\s+table|delete\s+from|insert\s+into|union\s+select)"),
]


def is_safe_question(question: str) -> tuple[bool, str]:
    for pattern in UNSAFE_PATTERNS:
        if pattern.search(question):
            return False, "The question looks like an unsafe or injection-style request."
    return True, "Question accepted."


def run_rag(question: str) -> RagResult:
    safe, reason = is_safe_question(question)
    if not safe:
        return RagResult(question=question, retrieved_documents=[], answer=reason, sources="No sources.")

    retrieved_documents = retrieve_documents(question, top_k=TOP_K)
    answer = generate_answer(question, retrieved_documents, model=LLM_MODEL)
    return RagResult(
        question=question,
        retrieved_documents=retrieved_documents,
        answer=answer,
        sources=format_sources(retrieved_documents),
    )


def query_rag(question: str) -> str:
    try:
        result = run_rag(question)
        return result.answer if result.answer else format_context(result.retrieved_documents)
    except Exception as exc:
        return f"Code explainer RAG agent error: {exc}"


def load_index_available() -> bool:
    return os.path.exists(INDEX_FILE)


if __name__ == "__main__":
    print("Code explainer RAG agent")
    print("Type 'quit' to exit.")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        print(query_rag(question))
