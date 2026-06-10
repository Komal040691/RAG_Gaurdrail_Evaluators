# Code Explainer RAG Agent

A simple, student-friendly Retrieval-Augmented Generation (RAG) project built with **plain Python**, **TF-IDF retrieval**, **Pydantic**, and **OpenAI as an optional answer generator**.

The current version is designed as a **code explainer learning project**. It uses markdown, text, code, or PDF documents to teach students how a local RAG workflow can index files, retrieve relevant chunks, and produce grounded explanations.

## What This Project Teaches

This project is split into four clear parts:

1. `ingestion.py`
   Turns PDF, markdown, text, and code files into a searchable local index.
2. `rag_agent.py`
   Runs the retrieval and answer-generation flow.
3. `main.py`
   Runs the interactive CLI so users can ask questions.
4. `rag_evaluator/`
   Optional evaluation helpers for search, answer quality, and LLM-based judging.

## Architecture

```text
PDF files
  -> ingestion.py
   -> chunks + TF-IDF index

User question
    -> optional safety check
    -> retrieve relevant chunks
    -> answer generation
    -> final response with sources
```

## Project Flow

### 1. Ingestion Phase

`ingestion.py` prepares the knowledge base.

It does four things:

1. Load PDF, markdown, text, and code files from `data/`
2. Split the loaded text into smaller chunks
3. Build a local TF-IDF index for those chunks
4. Save the index in `rag_index/index.pkl`

Important idea for students:

Ingestion is like preparing a library before the assistant can answer questions.

### 2. Code Explainer Agent Phase

`rag_agent.py` now defines a more agentic LangGraph workflow that matches a classroom-friendly pattern:

`rag_agent.py` now runs a much simpler flow:

```text
user question
   -> safety check
   -> retrieve relevant chunks
   -> generate answer
   -> return answer + sources
```

This keeps the learning surface focused on the RAG loop itself rather than the orchestration framework.

### 3. Application Phase

`main.py` is the interactive command-line app.

It:

1. Checks whether the vector database exists
2. Starts a question-answer loop
3. Sends each user question through the RAG retrieval and answer flow

## Project Structure

```text
RAG_AI_Agent/
|-- main.py            # Interactive CLI app
|-- ingestion.py       # PDF/text/code loading, chunking, and local index creation
|-- rag_agent.py       # Plain Python RAG retrieval and answer flow
|-- rag_evaluator/     # Search, answer, and LLM-judge evaluation module
|-- requirements.txt   # Python dependencies
|-- .env.example       # Environment variable template
|-- data/              # Put your PDFs, markdown, text, or code files here
`-- rag_index/        # Local index created after ingestion
```

## Setup

### 1. Create and activate a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Create your `.env` file

On Windows PowerShell:

```powershell
copy .env.example .env
```

Then open `.env` and add your `OPENAI_API_KEY`.

Note:

- The LLM answer generation uses OpenAI.
- The embedding model is local HuggingFace, so embeddings do not need an OpenAI embedding API call.

### 4. Add source files

Put your PDF, markdown, text, or code files into the `data/` folder.

## How To Run

### Step 1: Build the vector database

```powershell
python ingestion.py
```

This reads supported source files from `data/` and creates the local Chroma vector database in `chroma_db/`.

### Step 2: Start the RAG app

```powershell
python main.py
```

Then ask questions such as:

```text
What does the main RAG graph do step by step?
How does the code decide between a quick and detailed answer?
What happens if the vector database is missing?
Explain the guardrail flow in simple terms.
```

### Optional: Run the agent file directly

If you want to test only the LangGraph agent without the chat loop:

```powershell
python rag_agent.py
```

To exit:

```text
quit
```

## Rebuilding the Vector Database

If you change the PDFs or change chunking settings in `ingestion.py`, rebuild the vector database.

On Windows PowerShell:

```powershell
Remove-Item -Recurse -Force .\chroma_db
python ingestion.py
```

Then run:

```powershell
python main.py
```

## Student-Friendly Customization Points

Students can safely experiment with these values first:

In `ingestion.py`:

- `CHUNK_SIZE`
- `CHUNK_OVERLAP`
- `EMBEDDING_MODEL`

In `rag_agent.py`:

- `TOP_K`
- `LLM_MODEL`
- `TEMPERATURE`
- prompts inside `understand_question`
- prompts inside the specialist nodes
- routing logic in `pick_response_mode`

These are good starting points for assignments because they let students see how retrieval and generation behavior changes without needing to redesign the whole project.

## Suggested Learning Path

1. Read `ingestion.py` to understand how documents become searchable.
2. Read `rag_agent.py` to understand the core LangGraph workflow.
3. Read `guardrails_rag_graph.py` to see guardrails and evaluation wrapped around that workflow.
4. Run `python ingestion.py`
5. Run `python rag_agent.py` if you want to test only the core teaching graph.
6. Run `python main.py` for the full guardrails + RAG + evaluation pipeline.
7. Change one setting at a time and observe the result.

## Current RAG Design

This project now uses a simple plain-Python RAG loop.

The core flow in `rag_agent.py` is:

```text
question -> safety check -> retrieve chunks -> generate answer -> return response
```

That makes it a strong base for future student extensions such as:

- adding a query rewriter
- adding answer checking
- adding conversation memory
- switching retrieval strategies
- adding more document-specific ranking rules

## RAG Evaluator Module

This repository also includes a production-oriented `rag_evaluator` package for measuring retrieval quality, generated-answer quality, and LLM-as-a-judge hallucination risk.

### Installation

For editable local development:

```powershell
pip install -e .
```

To include the optional LLM judge dependency:

```powershell
pip install -e ".[llm]"
```

### Quick Start

```python
from datetime import UTC, datetime

from rag_evaluator import (
    AnswerEvalInput,
    AnswerEvaluator,
    LLMJudge,
    RAGEvaluationReport,
    RetrievedDocument,
    SearchEvaluator,
    SearchResult,
)
from rag_evaluator.utils import format_report

query = "What is Apple's Q3 2024 revenue?"
sources = [
    "Apple Q3 2024 earnings report: revenue was $85.5 Billion, up 5% year-over-year.",
    "Apple stock price today.",
]

search_result = SearchResult(
    query=query,
    total_relevant_in_db=1,
    retrieved_docs=[
        RetrievedDocument(doc_id="1", content=sources[0], is_relevant=True, relevance_score=1.0),
        RetrievedDocument(doc_id="2", content=sources[1], is_relevant=False),
    ],
)

search_metrics = SearchEvaluator().evaluate([search_result])
answer_metrics = AnswerEvaluator().evaluate(
    AnswerEvalInput(
        query=query,
        generated_answer="Apple's Q3 2024 revenue was $85.5 billion, up 5%.",
        reference_answer="Apple reported Q3 2024 revenue of $85.5 Billion, up 5% year-over-year.",
        source_documents=sources,
    )
)

# Optional: requires OPENAI_API_KEY or an OpenAI-compatible internal endpoint.
# judge = LLMJudge(model="gpt-4o", base_url="https://your-internal-llm-endpoint")
# judge_metrics = judge.evaluate(query, generated_answer, sources)

report = RAGEvaluationReport(
    query=query,
    search_metrics=search_metrics,
    answer_metrics=answer_metrics,
    llm_judge_metrics=None,
    timestamp=datetime.now(UTC).isoformat(),
)
print(format_report(report))
```

Run the full example:

```powershell
python examples/run_evaluation.py
```

### Metrics Reference

| Metric | Type | Question | Range | Good Value |
| --- | --- | --- | --- | --- |
| MRR | Search | How fast to first relevant doc? | 0-1 | >0.8 |
| MAP | Search | Overall ranking quality? | 0-1 | >0.7 |
| Precision | Search | What % retrieved are relevant? | 0-1 | >0.8 |
| Recall | Search | What % of relevant docs found? | 0-1 | >0.7 |
| F1 | Search | Balance of precision & recall? | 0-1 | >0.7 |
| NDCG | Search | Ranking quality with position weighting? | 0-1 | >0.8 |
| ROUGE-1 | Answer | Word overlap (unigram)? | 0-1 | >0.5 |
| ROUGE-2 | Answer | Phrase overlap (bigram)? | 0-1 | >0.3 |
| ROUGE-L | Answer | Longest common subsequence? | 0-1 | >0.4 |
| Fuzzy | Answer | String similarity with typo tolerance? | 0-100 | >70 |
| Grounding% | LLM | What % of sources support answer? | 0-100 | >80% |
| TP% | LLM | What % of claims are supported? | 0-100 | >90% |
| FP% | LLM | What % of claims are hallucinated? | 0-100 | <10% |
| Relevancy | LLM | Is answer direct and not evasive? | 0-1 | 1 |

## Quick Start Commands

If you just want the minimum commands on Windows PowerShell:

```powershell
cd "c:\Users\nisar\Documents\AI Builder 3\Projects\RAG_AI_Agent"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python ingestion.py
python main.py
```
