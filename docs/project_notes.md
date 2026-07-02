# Project Notes

## Agent Workflow

CareerLens Agent wraps the retrieval pipeline with a lightweight Agentic RAG workflow:

1. LLM Planner generates a structured JSON plan with task mode, execution steps, tools, and response style.
2. Tool Routing dynamically selects memory search, hybrid retrieval, job matching, resume diagnosis, interview coaching, or gap analysis.
3. ReAct records Thought, Action, and Observation for each tool call.
4. Reflection checks evidence coverage, tool failures, and the risk of unsupported claims.
5. Structured Memory maintains target roles, skill tags, project tags, improvement gaps, and expression preferences.

## Retrieval Strategy

- Dense retrieval: Milvus Lite stores embedding vectors for semantic recall.
- Sparse retrieval: BM25 improves exact keyword matching for project terms, model names, and job requirements.
- Fusion: Reciprocal Rank Fusion combines dense and sparse rankings to reduce missed recall.

## Runtime Files

The application creates local database and index files under `database/` at runtime:

- SQLite chat database
- Milvus Lite vector database
- BM25 corpus cache
- Structured agent memory

These files are intentionally excluded from GitHub because they are local runtime artifacts.
