"""Entry point for building the local code/document RAG index."""

from __future__ import annotations

from dotenv import load_dotenv

from rag_core import *


if __name__ == "__main__":
    load_dotenv()
    run_ingestion()
