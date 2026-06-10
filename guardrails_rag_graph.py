"""Compatibility shim for the old guardrailed entrypoint.

The project now uses a plain Python RAG pipeline in `rag_agent.py`. This file
keeps the old module path available for anyone who still imports it, but it no
longer depends on LangChain or LangGraph.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag_agent import RagResult, is_safe_question, query_rag, run_rag


@dataclass(slots=True)
class GuardedRAGState:
    user_question: str = ""
    sanitized_input: str = ""
    final_response: str = ""
    blocked_message: str = ""


def run_with_guardrails(question: str, reference_answer: str = "") -> dict:
    safe, reason = is_safe_question(question)
    if not safe:
        final_response = (
            f"Your request could not be processed.\n"
            f"{'=' * 50}\n"
            f"Reason: {reason}\n\n"
            f"Please ask a code, debugging, or documentation question instead."
        )
        return {
            "final_response": final_response,
            "messages": ["[guardrails] BLOCKED"],
            "reference_answer": reference_answer,
        }

    result: RagResult = run_rag(question)
    final_response = result.answer
    if result.sources:
        final_response = f"{final_response}\n\nSources:\n{result.sources}"

    return {
        "final_response": final_response,
        "messages": ["[guardrails] PASSED"],
        "reference_answer": reference_answer,
        "retrieved_documents": result.retrieved_documents,
    }


if __name__ == "__main__":
    print("Plain RAG compatibility mode")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        print(query_rag(question))
