"""Core utilities for the code explainer RAG project.

This module keeps the implementation lightweight and dependency-free at the
retrieval layer:
- PDF, markdown, text, and code files are loaded directly with standard
  Python and `pypdf`
- chunks are indexed locally with TF-IDF
- retrieval is done with cosine similarity
- answer generation uses OpenAI when available, with a local extractive
  fallback when it is not
"""

from __future__ import annotations

import json
import os
import pickle
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_DIR = "data"
INDEX_DIR = "rag_index"
INDEX_FILE = Path(INDEX_DIR) / "index.pkl"

SUPPORTED_SOURCE_EXTENSIONS = {".pdf", ".md", ".txt", ".py", ".js", ".ts", ".json", ".yaml", ".yml"}

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
LLM_MODEL = "gpt-4.1-mini"
TEMPERATURE = 0


@dataclass(slots=True)
class RAGDocument:
    """A small document object used throughout the project."""

    page_content: str
    metadata: dict[str, Any]


def print_step(title: str) -> None:
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def ensure_data_directory(data_dir: str) -> bool:
    if os.path.exists(data_dir):
        return True

    os.makedirs(data_dir)
    print(f"Created '{data_dir}/'. Add PDF, text, markdown, or code files there, then run ingestion again.")
    return False


def get_source_paths(data_dir: str) -> list[str]:
    source_filenames = sorted(
        filename
        for filename in os.listdir(data_dir)
        if Path(filename).suffix.lower() in SUPPORTED_SOURCE_EXTENSIONS
    )
    return [os.path.join(data_dir, filename) for filename in source_filenames]


def get_pdf_paths(data_dir: str) -> list[str]:
    pdf_filenames = sorted(
        filename for filename in os.listdir(data_dir) if filename.lower().endswith(".pdf")
    )
    return [os.path.join(data_dir, filename) for filename in pdf_filenames]


def load_pdf_documents(pdf_paths: Iterable[str]) -> list[RAGDocument]:
    documents: list[RAGDocument] = []

    for pdf_path in pdf_paths:
        pdf_name = os.path.basename(pdf_path)
        print(f"Loading PDF: {pdf_name}")
        try:
            reader = PdfReader(pdf_path)
            for page_index, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                if not text:
                    continue
                documents.append(
                    RAGDocument(
                        page_content=text,
                        metadata={
                            "source": pdf_path,
                            "page": page_index,
                            "file_type": "pdf",
                        },
                    )
                )
        except Exception as exc:
            print(f"Skipping PDF '{pdf_name}' because it could not be read: {exc}")

    return documents


def load_text_document(file_path: str) -> list[RAGDocument]:
    source_path = Path(file_path)

    try:
        content = source_path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError as exc:
        print(f"Skipping source '{source_path.name}' because it could not be read: {exc}")
        return []

    if not content:
        print(f"Skipping empty source file: {source_path.name}")
        return []

    return [
        RAGDocument(
            page_content=content,
            metadata={
                "source": str(source_path),
                "page": 0,
                "file_type": source_path.suffix.lower().lstrip("."),
            },
        )
    ]


def load_source_documents(data_dir: str = DATA_DIR) -> list[RAGDocument]:
    if not ensure_data_directory(data_dir):
        return []

    source_paths = get_source_paths(data_dir)
    if not source_paths:
        print(
            f"No supported source files found in '{data_dir}/'. Add PDFs, markdown, text, or code files and try again."
        )
        return []

    documents: list[RAGDocument] = []
    for source_path in source_paths:
        suffix = Path(source_path).suffix.lower()
        if suffix == ".pdf":
            documents.extend(load_pdf_documents([source_path]))
        else:
            documents.extend(load_text_document(source_path))

    print(f"Loaded {len(documents)} document source(s) from {len(source_paths)} file(s).")
    return documents


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []

    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        if end < len(normalized):
            preferred_end = max(
                normalized.rfind("\n\n", start, end),
                normalized.rfind("\n", start, end),
                normalized.rfind(". ", start, end),
                normalized.rfind(" ", start, end),
            )
            if preferred_end > start + chunk_size // 2:
                end = preferred_end + 1

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(normalized):
            break

        start = max(end - chunk_overlap, start + 1)

    return chunks


def split_documents(documents: list[RAGDocument]) -> list[RAGDocument]:
    chunks: list[RAGDocument] = []

    for document in documents:
        chunk_texts = _chunk_text(document.page_content)
        total_chunks = len(chunk_texts)
        for chunk_index, chunk_text in enumerate(chunk_texts, start=1):
            metadata = dict(document.metadata)
            metadata["chunk_index"] = chunk_index
            metadata["chunk_count"] = total_chunks
            chunks.append(RAGDocument(page_content=chunk_text, metadata=metadata))

    print(
        f"Created {len(chunks)} chunk(s) "
        f"(chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP})."
    )
    return chunks


def build_embedding_model() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b",
    )


def _serialize_documents(chunks: list[RAGDocument]) -> list[dict[str, Any]]:
    return [asdict(chunk) for chunk in chunks]


def create_vector_store(chunks: list[RAGDocument]) -> dict[str, Any]:
    if not chunks:
        raise ValueError("No chunks were created from the source documents.")

    texts = [chunk.page_content for chunk in chunks]
    vectorizer = build_embedding_model()
    matrix = vectorizer.fit_transform(texts)

    os.makedirs(INDEX_DIR, exist_ok=True)
    payload = {
        "model": "tfidf",
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "documents": _serialize_documents(chunks),
        "vectorizer": vectorizer,
        "matrix": matrix,
    }

    with open(INDEX_FILE, "wb") as handle:
        pickle.dump(payload, handle)

    print(f"Saved vector index to '{INDEX_FILE.as_posix()}'.")
    return payload


def run_ingestion() -> dict[str, Any] | None:
    try:
        print_step("STEP 1: LOAD SOURCE DOCUMENTS")
        documents = load_source_documents(DATA_DIR)
        if not documents:
            return None

        print_step("STEP 2: SPLIT DOCUMENTS INTO CHUNKS")
        chunks = split_documents(documents)

        print_step("STEP 3: CREATE THE LOCAL VECTOR INDEX")
        index = create_vector_store(chunks)

        print()
        print("Ingestion complete. Your documents are ready for retrieval.")
        return index
    except Exception as exc:
        print()
        print(f"Ingestion failed: {exc}")
        print("Fix the source files or environment issue and run ingestion again.")
        return None


def load_index() -> dict[str, Any]:
    if not INDEX_FILE.exists():
        raise FileNotFoundError(f"Vector index '{INDEX_FILE.as_posix()}' was not found. Run ingestion first.")

    with open(INDEX_FILE, "rb") as handle:
        payload = pickle.load(handle)

    required_keys = {"documents", "vectorizer", "matrix"}
    if not required_keys.issubset(payload):
        raise RuntimeError("The local vector index is incomplete. Re-run ingestion.")

    return payload


def documents_from_payload(payload: dict[str, Any]) -> list[RAGDocument]:
    return [RAGDocument(page_content=item["page_content"], metadata=dict(item["metadata"])) for item in payload["documents"]]


def retrieve_documents(question: str, top_k: int = TOP_K) -> list[RAGDocument]:
    payload = load_index()
    vectorizer: TfidfVectorizer = payload["vectorizer"]
    matrix = payload["matrix"]
    documents = documents_from_payload(payload)

    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix).ravel()
    ranked_indices = np.argsort(scores)[::-1]

    retrieved: list[RAGDocument] = []
    for index in ranked_indices[:top_k]:
        if scores[index] <= 0:
            continue
        metadata = dict(documents[index].metadata)
        metadata["score"] = float(scores[index])
        retrieved.append(RAGDocument(page_content=documents[index].page_content, metadata=metadata))

    return retrieved


def format_context(documents: list[RAGDocument]) -> str:
    if not documents:
        return "No relevant context was retrieved from the index."

    return "\n\n---\n\n".join(document.page_content for document in documents)


def format_sources(documents: list[RAGDocument]) -> str:
    if not documents:
        return "No sources retrieved."

    formatted_sources = []
    for index, document in enumerate(documents, start=1):
        source_file = document.metadata.get("source", "Unknown source")
        page_number = document.metadata.get("page", "?")
        page_label = page_number + 1 if isinstance(page_number, int) else page_number
        chunk_index = document.metadata.get("chunk_index")
        chunk_label = f", Chunk {chunk_index}" if isinstance(chunk_index, int) else ""
        formatted_sources.append(f"[{index}] {source_file} (Page {page_label}{chunk_label})")

    return "\n".join(formatted_sources)


def _extractive_answer(question: str, documents: list[RAGDocument]) -> str:
    if not documents:
        return "I could not find relevant material in the indexed files. Try adding a PDF, text, or code file to the data folder and run ingestion again."

    summary_lines = ["I found these relevant excerpts in your indexed files:"]
    for document in documents[:3]:
        source_file = document.metadata.get("source", "Unknown source")
        page_number = document.metadata.get("page", "?")
        page_label = page_number + 1 if isinstance(page_number, int) else page_number
        snippet = document.page_content.replace("\n", " ").strip()
        if len(snippet) > 320:
            snippet = snippet[:320].rsplit(" ", 1)[0] + "..."
        summary_lines.append(f"- {source_file} (Page {page_label}): {snippet}")

    summary_lines.append("")
    summary_lines.append("Sources:")
    summary_lines.append(format_sources(documents))
    return "\n".join(summary_lines)


def generate_answer(question: str, documents: list[RAGDocument], model: str = LLM_MODEL, temperature: int = TEMPERATURE) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            from openai import OpenAI
        except ImportError:
            pass
        else:
            client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL") or None)
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful code explainer assistant. Use only the provided context. "
                            "If the context is insufficient, say so clearly instead of inventing details."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"User question:\n{question}\n\n"
                            f"Context:\n{format_context(documents)}\n\n"
                            f"Sources:\n{format_sources(documents)}"
                        ),
                    },
                ],
            )
            content = response.choices[0].message.content or ""
            return content.strip() or _extractive_answer(question, documents)

    return _extractive_answer(question, documents)


def to_json_ready_documents(documents: list[RAGDocument]) -> str:
    return json.dumps(_serialize_documents(documents), indent=2)
