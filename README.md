<br># 🧠 Agentic MedBot

### *"Most RAG pipelines just wrap an LLM. This one thinks, evaluates, and self-optimizes."*

---

## Overview

**Agentic MedBot** is a production-grade, autonomous Retrieval-Augmented Generation system built on a **LangGraph Directed Acyclic Graph (DAG)** that doesn't just retrieve and respond — it *learns which retrieval strategy works best for each type of medical query* through real-time reinforcement learning.

The system ingests a 4,500+ page medical encyclopedia, decomposes it into 15,000+ semantic chunks, and serves answers through an 8-node agentic pipeline that includes query rewriting, semantic caching, multi-strategy retrieval, LLM-as-a-Judge evaluation, and policy optimization — all orchestrated as a stateful, checkpointed graph with full conversational memory.

Every query that flows through the system makes it smarter. Over time, the agent converges on an optimal per-query-type routing policy without any human intervention.

---

## Key Features

| Capability | Implementation |
|---|---|
| **Contextual Multi-Armed Bandit Router** | ε-greedy policy with exponential decay learns which of 5 retrieval strategies (Dense, Sparse, HyDE, Step-Back, Hybrid RRF) performs best for each query type (factual, analytical, creative, comparison). Q-Table is persisted and updated via Bellman EMA after every interaction. |
| **LLM-as-a-Judge Evaluation** | Gemini 2.5 Pro with Pydantic structured output scores retrieval quality on a `[0.0, 1.0]` rubric. Scores feed directly into the bandit's reward signal — closing the RL loop autonomously. |
| **100% Local Embeddings & Vector Store** | `all-MiniLM-L6-v2` (HuggingFace) + ChromaDB. Zero embedding API calls. Zero vendor lock-in. Runs entirely on CPU. |
| **Semantic Cache** | A secondary ChromaDB instance caches prior Q&A pairs. Semantically similar queries (L2 distance < 0.3) short-circuit the entire pipeline and return instantly — no LLM call, no retrieval, no cost. |
| **Conversational Memory** | LangGraph `MemorySaver` checkpointer + a dedicated `rewrite_query` node that resolves anaphoric follow-ups ("tell me more", "what about side effects?") into fully standalone queries before retrieval. |
| **SQLite LLM Cache** | Exact-match LangChain cache eliminates redundant Gemini API calls for identical prompts across classification, evaluation, and generation. |
| **5 Retrieval Strategies** | Dense (vector cosine), Sparse (BM25 with regex tokenizer), HyDE (hypothetical document embeddings), Step-Back (entity-preserving abstraction), Hybrid (Reciprocal Rank Fusion of Dense + Sparse). |
| **Real-Time Dashboard** | Vite + Chart.js frontend visualizes the agent's thought process, Q-Table heatmap, epsilon decay, and evaluation scores in real time. |

---

## System Architecture

```
                          ┌─────────────────────────────────────────────────┐
                          │              LangGraph DAG (8 Nodes)            │
                          │                                                 │
  User Query ───▶ [ Rewrite ] ───▶ [ Semantic Cache ] ──── HIT ───▶ END    │
                          │                │                                │
                          │              MISS                               │
                          │                ▼                                │
                          │        [ Classify Query ]                       │
                          │                │                                │
                          │                ▼                                │
                          │    [ ε-Greedy Route (Bandit) ]                  │
                          │                │                                │
                          │    ┌───────────┼───────────┐                    │
                          │    ▼           ▼           ▼                    │
                          │  Dense    HyDE/Step    Hybrid                   │
                          │  Sparse     Back        RRF                    │
                          │    └───────────┼───────────┘                    │
                          │                ▼                                │
                          │     [ LLM-as-Judge Evaluate ]                   │
                          │                │                                │
                          │                ▼                                │
                          │     [ Policy Learner (Q-Update) ]               │
                          │                │                                │
                          │                ▼                                │
                          │     [ Generate Answer + Cache ]                 │
                          │                │                                │
                          │                ▼                                │
                          │              END ───▶ Response to User          │
                          └─────────────────────────────────────────────────┘
```

![Architecture](docs/architecture.png)

---

## The Tech Stack

| Layer | Technology |
|---|---|
| **Agent Orchestration** | LangGraph (Stateful DAG with checkpointing) |
| **LLM Framework** | LangChain (Prompts, Structured Output, Caching) |
| **LLM** | Google Gemini 2.5 Pro |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` (local, CPU) |
| **Vector Database** | ChromaDB (persistent, local) |
| **Sparse Retrieval** | BM25 (rank-bm25 with regex tokenizer) |
| **Backend API** | FastAPI + Uvicorn |
| **Frontend** | Vite + Vanilla JS + Chart.js |
| **Data Source** | The Gale Encyclopedia of Medicine, 3rd Edition (4,505 pages) |

---

## Getting Started

### Prerequisites

- Python 3.11+
- Node.js 18+
- A [Google Gemini API Key](https://aistudio.google.com/apikey)

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/agentic-medbot.git
cd agentic-medbot
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
cd frontend && npm install && cd ..
```

### 3. Configure Environment

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 4. Ingest the Knowledge Base

Place the encyclopedia PDF in the project root, then run:

```bash
python data_ingestion.py
```

> This parses all 4,505 pages, chunks them into ~15,000 fragments, and indexes them into ChromaDB + BM25. Takes ~10 minutes on CPU.

### 5. Launch the Application

**Terminal 1 — Backend:**
```bash
uvicorn api:app --reload
```

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```

Open **http://localhost:5173** and start querying.

### 6. (Optional) Pre-Train the Router

Run the simulation engine to pre-train the Q-Table with diverse medical queries:

```bash
python simulate.py
```

---

## Project Structure

```
agentic-medbot/
├── agent.py              # LangGraph DAG: 8-node agentic pipeline
├── retrieval.py           # 5 retrieval strategies + BM25/Chroma
├── data_ingestion.py      # PDF → Chunks → ChromaDB + BM25
├── api.py                 # FastAPI backend
├── simulate.py            # RL simulation engine for Q-Table pre-training
├── frontend/
│   ├── index.html         # Dashboard shell
│   └── src/
│       ├── main.js        # Chat + Q-Table visualization logic
│       └── style.css      # Glassmorphism dark-mode design system
├── database/
│   ├── chroma_db/         # Persistent vector store
│   ├── cache_db/          # Semantic cache store
│   ├── bm25_index.pkl     # Serialized BM25 index
│   ├── q_table.json       # Learned routing policy
│   └── .langchain.db      # SQLite LLM response cache
├── .env                   # API keys
└── README.md
```

---

## How the RL Loop Works

```
1.  Query arrives → classified into {factual, analytical, creative, comparison}
2.  ε-greedy router selects a retrieval strategy (explore vs. exploit)
3.  Retrieved context is scored by an LLM Judge on a [0.0, 1.0] rubric
4.  Score is fed back as a reward signal:
      Q(state, action) ← (1 - α) · Q(state, action) + α · reward
5.  Over hundreds of queries, ε decays → agent converges on optimal policy
```

---

## License

MIT

---

<p align="center">
  Built with 🧠 LangGraph · 🔗 LangChain · 💎 Gemini 2.5 Pro · 🏥 15,000+ medical knowledge fragments
</p>
