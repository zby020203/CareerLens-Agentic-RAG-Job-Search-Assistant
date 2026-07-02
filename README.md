# CareerLens Agent

CareerLens Agent is an Agentic RAG system for job-search document analysis. It supports job descriptions, resumes, project notes, and interview-preparation materials, then generates job-fit analysis, resume diagnosis, and mock interview suggestions with traceable retrieval evidence and agent execution steps.

## Highlights

1. End-to-end job-search workflow covering document upload, job matching, resume diagnosis, and mock interview.
2. LLM Planner that generates structured JSON plans, including task mode, execution steps, tool list, and response style.
3. Dynamic tool routing across memory search, hybrid retrieval, job matching, resume diagnosis, interview coaching, and gap analysis.
4. ReAct-style execution trace with Thought, Action, and Observation displayed in the frontend.
5. Structured long-term memory for target roles, skill tags, project tags, improvement gaps, and expression preferences.
6. Hybrid retrieval with Milvus dense retrieval, BM25 sparse retrieval, and RRF ranking fusion.
7. Full-stack workflow with account login, multi-session chat, document upload, streaming response, persistence, and evaluation entrypoints.

## Architecture

```plain
CareerLens Agent
├── Frontend
│   └── HTML/CSS/JavaScript workspace with streaming chat
├── API Service
│   └── FastAPI, SQLAlchemy, SQLite, session management
├── Agent Layer
│   └── LLM Planner, Tool Routing, ReAct trace, Reflection, Structured Memory
├── RAG Layer
│   └── LangChain, Qwen, DashScope Embedding
├── Retrieval Layer
│   └── Milvus Lite dense retrieval + BM25 sparse retrieval + RRF fusion
└── Evaluation
    └── Retrieval and generation quality checks
```

## Project Structure

```plain
├── app/
│   ├── api/api_service.py       # FastAPI service, upload, sessions, streaming chat
│   ├── core/agent.py            # LLM Planner, tool routing, ReAct, reflection, memory
│   ├── core/knowledge_base.py   # Chunking, embedding, Milvus write, BM25 corpus update
│   ├── core/rag.py              # LangChain RAG pipeline
│   ├── core/vector_stores.py    # Milvus + BM25 + RRF hybrid retrieval
│   └── evaluation/evaluator.py  # Evaluation module
├── data/                        # Example job-search knowledge-base files
├── database/                    # Runtime database directory, generated locally
├── docs/                        # Project notes
├── html/index.html              # Frontend workspace
├── screenshots/                 # Feature screenshots
├── requirements.txt
└── run_evaluation.py
```

## Tech Stack

- Backend: Python, FastAPI, SQLAlchemy, SQLite
- Agent: LLM Planner, dynamic tool routing, ReAct trace, reflection, structured memory
- RAG: LangChain, Qwen, DashScope Embedding
- Retrieval: Milvus Lite, BM25, RRF
- Frontend: HTML, CSS, JavaScript, streaming response
- Documents: txt, md, pdf parsing and knowledge-base ingestion

## Setup

Python 3.10 or 3.11 is recommended.

```bash
pip install -r requirements.txt
export DASHSCOPE_API_KEY="your-dashscope-api-key"
python -m app.api.api_service
```

Open the frontend:

```plain
http://localhost:8000/html/index.html
```

If `DASHSCOPE_API_KEY` is not configured, the agent falls back to a local rule-based planner. With the key configured, LLM Planner and LLM Reflection are enabled.

## Demo Flow

1. Register or log in.
2. Upload the example files from `data/`.
3. Use job matching mode to inspect Planner, Tool Routing, ReAct, and Reflection traces.
4. Use resume diagnosis mode to review project expression and structured memory.
5. Use mock interview mode to generate project follow-up questions and answer outlines.

## Evaluation

```bash
python run_evaluation.py --retrieval
python run_evaluation.py --gen
python run_evaluation.py
```

The evaluation set covers job requirements, resume projects, interview follow-ups, LoRA fine-tuning gaps, and internship-expression diagnosis.

## Screenshots

### Login

![Login](screenshots/01_login_page.png)

### Register

![Register](screenshots/02_register_page.png)

### Job Match And Agent Trace

![Job Match](screenshots/03_job_match.png)

### Document Upload

![Document Upload](screenshots/04_upload_page.png)

### Upload Success

![Upload Success](screenshots/05_upload_success.png)

### Resume Diagnosis

![Resume Diagnosis](screenshots/06_resume_diagnosis.png)

### Mock Interview

![Mock Interview](screenshots/07_mock_interview.png)

### Streaming Follow-Up

![Streaming Follow-Up](screenshots/08_send_question.png)

## Notes

- Runtime SQLite files, Milvus Lite databases, BM25 indexes, logs, local virtual environments, and API keys are excluded from the repository.
- The default configuration creates runtime files under `database/`.
- The frontend can run through the FastAPI static route after the backend service starts.
