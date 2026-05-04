# 🏗️ System Architecture — Agentic MedBot

> A deep-dive into the engineering decisions behind a self-optimizing, autonomous medical RAG system.

---

## Table of Contents

1. [The DAG Workflow (LangGraph)](#1-the-dag-workflow-langgraph)
2. [Contextual Multi-Armed Bandit (The Brain)](#2-contextual-multi-armed-bandit-the-brain)
3. [The Dual-Memory System](#3-the-dual-memory-system)
4. [Self-Reflection: LLM-as-a-Judge](#4-self-reflection-llm-as-a-judge)
5. [Retrieval Strategy Deep Dive](#5-retrieval-strategy-deep-dive)
6. [Data Flow Summary](#6-data-flow-summary)

---

## 1. The DAG Workflow (LangGraph)

The agent is not a chain. It is a **stateful Directed Acyclic Graph (DAG)** compiled via LangGraph, where each node is an autonomous function that reads from and writes to a shared `AgentState` dictionary. The graph is checkpointed per conversation thread, enabling true multi-turn interactions.

### 1.1 Node Execution Order

```
┌──────────┐    ┌───────────────┐    ┌──────────┐    ┌────────┐    ┌──────────┐    ┌──────────┐    ┌─────────┐    ┌──────────┐
│ REWRITE  │───▶│ SEMANTIC CACHE │───▶│ CLASSIFY │───▶│ ROUTE  │───▶│ RETRIEVE │───▶│ EVALUATE │───▶│  LEARN  │───▶│ GENERATE │
│  Query   │    │    Check      │    │  Query   │    │(Bandit)│    │ Context  │    │ (Judge)  │    │(Q-Table)│    │  Answer  │
└──────────┘    └───────┬───────┘    └──────────┘    └────────┘    └──────────┘    └──────────┘    └─────────┘    └──────────┘
                        │
                   cache_hit?
                   ┌────┴────┐
                   │  True   │
                   ▼         │
                  END      False ───▶ CLASSIFY (continues pipeline)
```

### 1.2 Node-by-Node Breakdown

#### Node 1: `rewrite_query`
**Purpose:** Resolves conversational follow-ups into fully standalone queries.

A common failure mode in conversational RAG is when a user asks *"What are its side effects?"* — the retriever searches for the literal string, which returns garbage. This node intercepts that.

- **If no chat history exists:** The query passes through untouched. Zero overhead.
- **If history exists:** The last 4 messages are formatted and sent to `creative_llm` (temperature=0.7) with a strict prompt that rewrites the query into a self-contained medical question while preserving the user's exact intent for meta-questions like *"What did I ask?"*.

```
Input:  "What about its side effects?"
History: [User: "Tell me about metformin", Assistant: "Metformin is a biguanide..."]
Output: "What are the side effects of metformin?"
```

#### Node 2: `check_semantic_cache`
**Purpose:** Short-circuits the entire pipeline for semantically similar queries.

This node performs an L2 distance search against a dedicated ChromaDB cache store. If a previously answered query is found with a distance **< 0.3** (high semantic similarity), the cached answer is returned immediately — bypassing classification, retrieval, evaluation, and generation entirely.

- **Cache HIT:** Returns `{answer, chat_history, cache_hit: True}` → graph routes to `END`.
- **Cache MISS:** Returns `{cache_hit: False}` → graph continues to `classify`.

This is the single most impactful latency optimization in the system. Repeated or paraphrased questions cost zero API calls and zero retrieval time.

#### Node 3: `classify_query`
**Purpose:** Determines the *type* of medical query to inform routing.

Gemini 2.5 Pro classifies the query into exactly one of four categories:

| Category | Example | Optimal Strategy |
|---|---|---|
| **Factual** | *"What is the ICD-10 code for hypertension?"* | Dense or Sparse |
| **Analytical** | *"Why does CKD cause anemia?"* | HyDE or Step-Back |
| **Creative** | *"Design a diet plan for GERD"* | HyDE |
| **Comparison** | *"Compare MRI vs CT for brain tumors"* | Hybrid RRF |

The classifier includes a robust fallback chain: strip quotes/punctuation → fuzzy substring match → default to `factual`. This eliminates a common failure mode where LLMs return `"factual."` instead of `factual`.

#### Node 4: `route_query`
**Purpose:** The ε-greedy bandit selects a retrieval strategy. (See [Section 2](#2-contextual-multi-armed-bandit-the-brain) for the full algorithm.)

#### Node 5: `retrieve_context`
**Purpose:** Executes the selected retrieval strategy against the knowledge base.

Dispatches to one of five strategies: `dense`, `sparse`, `hyde`, `step_back`, or `hybrid`. Includes automatic fallback — if the chosen strategy throws an exception (e.g., Chroma connection issue), the system falls back to `sparse` (BM25), which is fully in-memory and cannot fail.

#### Node 6: `evaluate_retrieval`
**Purpose:** The LLM Judge scores retrieval quality. (See [Section 4](#4-self-reflection-llm-as-a-judge) for details.)

#### Node 7: `policy_learner`
**Purpose:** Updates the Q-Table with the evaluation score as a reward signal. Increments the interaction counter for ε-decay.

#### Node 8: `generate_answer`
**Purpose:** Produces the final answer using retrieved context and conversation history.

The generation prompt includes two modes:
- **Medical mode:** Strictly uses only the retrieved context. If context is insufficient, the system explicitly says so rather than hallucinating.
- **Meta mode:** For conversational questions like *"What did I ask?"*, the model is permitted to answer from conversation history directly, ignoring retrieved context.

After generation, the Q&A pair is written to the semantic cache for future lookups.

---

## 2. Contextual Multi-Armed Bandit (The Brain)

The routing layer is not hardcoded. It is a **Contextual Multi-Armed Bandit** that learns the optimal retrieval strategy for each query type through real-time interaction.

### 2.1 Problem Formulation

| RL Concept | Implementation |
|---|---|
| **State** | Query type: `{factual, analytical, creative, comparison}` |
| **Actions** | Retrieval strategies: `{dense, sparse, hyde, step-back, hybrid}` |
| **Reward** | LLM Judge score ∈ `[0.0, 1.0]` |
| **Policy** | Q-Table mapping `(state, action) → expected_reward` |

This creates a `4 × 5 = 20` cell Q-Table that the agent optimizes over time.

### 2.2 The ε-Greedy Algorithm

At each query, the agent faces the **exploration-exploitation tradeoff:**

```python
if random() < ε:
    strategy = random_choice(STRATEGIES)      # EXPLORE: try something new
else:
    strategy = argmax(Q_TABLE[query_type])     # EXPLOIT: use the best known
```

### 2.3 Epsilon Decay Schedule

The exploration rate ε decays exponentially to ensure the agent explores aggressively early on and converges to exploitation as confidence grows:

```
ε(t) = max(ε_min, ε_initial · e^(-λ · t))
```

| Parameter | Value | Rationale |
|---|---|---|
| `ε_initial` | 0.50 | Start with 50% exploration |
| `ε_min` | 0.05 | Never fully stop exploring (handles distribution shift) |
| `λ (decay_rate)` | 0.005 | Slow decay — allows ~400 interactions to reach near-minimum |

```
Interaction 0:     ε = 0.500  (50% random)
Interaction 100:   ε = 0.303  (30% random)
Interaction 500:   ε = 0.041  (capped at 5%)
Interaction 1000+: ε = 0.050  (pure exploitation with 5% safety margin)
```

### 2.4 Q-Table Update Rule

After each interaction, the Q-value is updated using an **Exponential Moving Average** — a practical approximation of the Bellman equation for non-stationary environments:

```
Q(s, a) ← (1 - α) · Q(s, a) + α · reward
```

Where `α = 0.15` (learning rate). This means:
- 85% of the Q-value reflects historical performance
- 15% reflects the latest observation

This balance prevents a single outlier score from destabilizing a well-trained policy while still allowing adaptation to changing data distributions.

### 2.5 Example Q-Table After 100 Interactions

```json
{
    "factual":    {"dense": 0.72, "sparse": 0.68, "hyde": 0.45, "step-back": 0.51, "hybrid": 0.65},
    "analytical": {"dense": 0.55, "sparse": 0.42, "hyde": 0.78, "step-back": 0.71, "hybrid": 0.63},
    "creative":   {"dense": 0.38, "sparse": 0.31, "hyde": 0.82, "step-back": 0.60, "hybrid": 0.55},
    "comparison": {"dense": 0.50, "sparse": 0.45, "hyde": 0.61, "step-back": 0.48, "hybrid": 0.76}
}
```

**Reading this table:** For `analytical` queries, the agent has learned that `hyde` (0.78) consistently outperforms `sparse` (0.42). It will route analytical queries to HyDE ~95% of the time (at low ε).

---

## 3. The Dual-Memory System

The agent maintains two distinct memory layers, each serving a fundamentally different purpose.

### 3.1 Short-Term Conversational Memory (MemorySaver)

**Technology:** LangGraph `MemorySaver` checkpointer

**Purpose:** Maintains per-thread conversation state across turns.

**Mechanism:** Every node in the DAG reads from and writes to a shared `AgentState`. The `MemorySaver` checkpointer serializes this state after each graph execution and restores it on the next invocation with the same `thread_id`.

```python
# Each call with the same thread_id resumes from previous state
config = {"configurable": {"thread_id": "ui_session"}}
result = graph.invoke({"query": "Tell me about metformin"}, config)
# On next call, chat_history already contains the previous exchange
result = graph.invoke({"query": "What about its side effects?"}, config)
```

**State persisted per thread:**
- `query` — the (potentially rewritten) query
- `chat_history` — list of `HumanMessage` / `AIMessage` objects
- `query_type`, `chosen_strategy`, `eval_score` — decision audit trail
- `answer` — the generated response
- `cache_hit` — whether the semantic cache was used

**Design decision:** The `generate_answer` node injects the last 4 messages from `chat_history` into the generation prompt as a `Previous Conversation` block. This window size balances context quality against token cost — older messages are rarely relevant to the current query and would dilute the prompt.

### 3.2 Semantic Cache (ChromaDB)

**Technology:** Secondary ChromaDB instance at `database/cache_db`

**Purpose:** Eliminates redundant computation for semantically equivalent queries.

**Mechanism:**

```
┌─────────────────────────────────────────────────────────┐
│                   Semantic Cache Flow                     │
│                                                          │
│  1. Embed incoming query with all-MiniLM-L6-v2           │
│  2. Search cache_db for nearest neighbor (k=1)           │
│  3. If L2 distance < 0.3 → CACHE HIT                    │
│     └─ Return cached answer from doc.metadata["answer"]  │
│  4. If distance ≥ 0.3 → CACHE MISS                      │
│     └─ Run full pipeline, then store result in cache     │
└─────────────────────────────────────────────────────────┘
```

**Why L2 distance < 0.3?**

ChromaDB uses L2 (Euclidean) distance by default. With normalized `all-MiniLM-L6-v2` embeddings (384 dimensions), an L2 distance of 0.3 corresponds roughly to a cosine similarity of ~0.955. This is an intentionally tight threshold — we only cache-hit on near-paraphrases, not loosely related queries.

| L2 Distance | Cosine Similarity | Interpretation |
|---|---|---|
| 0.0 | 1.000 | Identical query |
| 0.1 | 0.995 | Trivial rephrasing |
| 0.3 | ~0.955 | **Threshold** — strong paraphrase |
| 0.5 | ~0.875 | Related but different intent |
| 1.0 | ~0.500 | Weak relation |

**Comparison of the two memory layers:**

| Dimension | Conversational Memory | Semantic Cache |
|---|---|---|
| **Scope** | Per-thread (session-isolated) | Global (cross-session) |
| **Storage** | In-memory (MemorySaver) | Persistent (ChromaDB on disk) |
| **Lookup** | Thread ID (exact match) | Embedding similarity (L2 < 0.3) |
| **Contents** | Full conversation state | Query → Answer pairs |
| **Latency** | ~0ms (dict lookup) | ~5ms (vector search) |
| **Purpose** | Multi-turn context | Avoid redundant LLM calls |

---

## 4. Self-Reflection: LLM-as-a-Judge

The evaluation node is the **feedback mechanism** that closes the reinforcement learning loop. Without it, the bandit would have no reward signal and could never learn.

### 4.1 The Evaluation Pipeline

```
Retrieved Documents ──▶ [ LLM Judge (Gemini 2.5 Pro) ] ──▶ Score ∈ [0.0, 1.0]
                              │                                    │
                              ▼                                    ▼
                        Pydantic Schema                    Q-Table Update
                        { score: float,                    Q(s,a) ← (1-α)Q + αR
                          reasoning: str }
```

### 4.2 Structured Output with Pydantic

The judge uses **Pydantic structured output** (not regex parsing) to guarantee a valid score on every call:

```python
class EvaluationScore(BaseModel):
    score: float = Field(description="A float score between 0.0 and 1.0")
    reasoning: str = Field(description="One-sentence explanation")

# Gemini returns a validated EvaluationScore object, not raw text
eval_llm = llm.with_structured_output(EvaluationScore)
```

This eliminates an entire class of parsing bugs — the LLM cannot return `"score: good"` or `0.8/1.0`. It must return a valid float.

### 4.3 Scoring Rubric

The judge evaluates retrieval quality against a strict 4-tier rubric:

| Score Range | Label | Criteria |
|---|---|---|
| **0.0 – 0.2** | Irrelevant | Completely off-topic. Using this context would produce a hallucination. |
| **0.3 – 0.5** | Tangential | Loosely related to the domain but missing the core answer. |
| **0.6 – 0.8** | Good | Provides partial coverage or strong contextual clues. |
| **0.9 – 1.0** | Perfect | Contains exact, verifiable facts to fully answer the query. |

### 4.4 The Reward → Learning Loop

The score flows directly into the policy learner:

```
1. Judge scores the retrieved context     →  reward = 0.85
2. Policy learner reads (query_type, strategy, reward)
3. Q-Table cell is updated:
     Q("analytical", "hyde") ← 0.85 × Q_old + 0.15 × 0.85
4. Interaction counter incremented        →  ε decays slightly
5. Q-Table persisted to database/q_table.json
```

Over hundreds of interactions, this produces a **convergent policy** where each query type routes to the strategy that historically produced the highest-quality retrieval for that type of question.

### 4.5 Handling Edge Cases

| Scenario | Behavior |
|---|---|
| **Empty retrieval** | Score defaults to `0.0`. The strategy is penalized. |
| **LLM evaluation fails** | Score defaults to `0.5` (neutral). No strategy is unfairly penalized. |
| **Score outside [0,1]** | Clamped via `max(0.0, min(1.0, score))`. |

---

## 5. Retrieval Strategy Deep Dive

The system implements five retrieval strategies, each optimized for different query characteristics:

### 5.1 Dense Retrieval
**Best for:** Factual queries with clear semantic meaning.

Embeds the query with `all-MiniLM-L6-v2` and performs cosine similarity search against the ChromaDB vector store. Returns the top-k nearest neighbors.

### 5.2 Sparse Retrieval (BM25)
**Best for:** Queries with specific medical terminology, drug names, or codes.

Uses a regex-tokenized BM25 index (`\w+` pattern, lowercased). Excels when the query contains exact keywords that appear verbatim in the knowledge base — something dense retrieval can miss due to embedding abstraction.

### 5.3 HyDE (Hypothetical Document Embeddings)
**Best for:** Analytical and creative queries where the answer's language differs from the question's language.

The LLM generates a *hypothetical answer paragraph* first, then that paragraph is embedded and used as the search query. This bridges the lexical gap between questions and answers.

```
Query:    "Why does chronic kidney disease cause anemia?"
HyDE Doc: "Chronic kidney disease leads to decreased production of erythropoietin
           by the kidneys, resulting in reduced red blood cell synthesis..."
Search:   embed(HyDE Doc) → similarity_search → top-k results
```

### 5.4 Step-Back Prompting
**Best for:** Overly specific queries that benefit from broader context.

The LLM rewrites the query at a higher abstraction level while **preserving the core medical entity** (a critical constraint added to prevent over-generalization hallucinations).

```
Query:     "What is the mechanism of action of SSRIs in treating OCD?"
Step-Back: "How do SSRIs work in the treatment of obsessive-compulsive disorder?"
```

### 5.5 Hybrid (Reciprocal Rank Fusion)
**Best for:** Comparison queries and complex questions that benefit from both semantic and keyword matching.

Runs both Dense and Sparse retrieval with `k*2` results each, then fuses them using **Reciprocal Rank Fusion (RRF)**:

```
RRF_score(doc) = Σ 1 / (k + rank_i)    where k = 60 (standard RRF constant)
```

Documents that rank highly in *both* retrieval systems receive the highest fused scores, capturing both semantic relevance and keyword precision.

---

## 6. Data Flow Summary

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        COMPLETE DATA FLOW                               │
│                                                                         │
│  User ──▶ Frontend (Vite:5173) ──▶ FastAPI (Uvicorn:8000) ──▶ Agent    │
│                                                                         │
│  Agent Pipeline:                                                        │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │ 1. rewrite_query     │ chat_history → standalone query          │   │
│  │ 2. check_cache       │ ChromaDB cache_db → HIT? return early    │   │
│  │ 3. classify_query    │ Gemini → {factual|analytical|creative|…} │   │
│  │ 4. route_query       │ Q-Table + ε-greedy → strategy selection  │   │
│  │ 5. retrieve_context  │ ChromaDB/BM25 → top-k documents         │   │
│  │ 6. evaluate_retrieval│ Gemini Judge → score ∈ [0,1]             │   │
│  │ 7. policy_learner    │ Bellman EMA → Q-Table update + ε decay   │   │
│  │ 8. generate_answer   │ Gemini + context + history → answer      │   │
│  │                      │ + cache population for future queries    │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  Response ──▶ FastAPI ──▶ Frontend (renders + visualizes Q-Table)       │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Appendix: Key Configuration Constants

| Constant | Value | Location | Purpose |
|---|---|---|---|
| `BATCH_SIZE` | 250 | `data_ingestion.py` | Chunks per Chroma insert batch |
| `chunk_size` | 1500 | `data_ingestion.py` | Characters per document fragment |
| `chunk_overlap` | 200 | `data_ingestion.py` | Overlap between adjacent chunks |
| `k` (retrieval) | 5 | `retrieval.py` | Number of documents retrieved |
| `α` (learning rate) | 0.15 | `agent.py` | Q-Table EMA update weight |
| `ε_initial` | 0.50 | `agent.py` | Starting exploration rate |
| `ε_min` | 0.05 | `agent.py` | Minimum exploration rate |
| `λ` (decay) | 0.005 | `agent.py` | Epsilon decay rate |
| Cache threshold | 0.3 | `agent.py` | L2 distance for cache hit |
| History window | 4 | `agent.py` | Messages injected into prompts |

---

<p align="center"><em>Architecture Document — Agentic MedBot v1.0</em></p>
