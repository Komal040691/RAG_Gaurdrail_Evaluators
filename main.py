"""Interactive question-answering app for the code explainer project.

Usage:
1. Put PDF, markdown, text, or code files inside `data/`
2. Run `python ingestion.py`
3. Run `python main.py`
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

from ingestion import INDEX_FILE
from rag_agent import query_rag


load_dotenv()


def print_banner() -> None:
    """Display a simple welcome banner."""
    print("=" * 60)
    print("Code Explainer RAG Agent - Plain Python RAG + PDF/Text/Code Index")
    print("=" * 60)


def vector_database_exists() -> bool:
    """Check whether ingestion has already created the local index file."""
    return os.path.exists(INDEX_FILE)


def print_setup_instructions() -> None:
    """Tell the user how to prepare the project if ingestion has not been run."""
    print("No local index found.")
    print()
    print("Run these steps first:")
    print("1. Put PDF, markdown, text, or code files inside the 'data/' folder")
    print("2. Run: python ingestion.py")
    print("3. Then run: python main.py")


def run_chat_loop() -> None:
    """Start the interactive question-answering loop."""
    print()
    print("Ask a question about your documents.")
    print("Type 'quit' to exit.")
    print()

    while True:
        question = input("You: ").strip()

        if not question:
            continue

        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            return

        try:
            answer = query_rag(question)
        except Exception as exc:
            answer = f"Error: {exc}"
        print()
        print(f"Assistant: {answer}")
        print()
        print("-" * 60)


def main() -> None:
    """Run the CLI application."""
    print_banner()
    print()

    if not vector_database_exists():
        print_setup_instructions()
        return

    print(f"Using local index at '{INDEX_FILE.as_posix()}'.")
    run_chat_loop()


if __name__ == "__main__":
    main()
