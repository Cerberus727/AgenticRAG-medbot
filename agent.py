import json
import random
from dotenv import load_dotenv
load_dotenv()
import logging
import math
from typing import TypedDict, Dict, Any, List
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field
from retrieval import RetrievalStrategies
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.globals import set_llm_cache
from langchain_community.cache import SQLiteCache

set_llm_cache(SQLiteCache(database_path="database/.langchain.db"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

Q_TABLE_FILE = "database/q_table.json"
STRATEGIES = ["dense", "sparse", "hyde", "step-back", "hybrid"]

class AgentState(TypedDict):
    query: str
    chat_history: List[Any]
    query_type: str
    chosen_strategy: str
    retrieved_docs: List[Any]
    eval_score: float
    eval_rubric: str
    answer: str
    cache_hit: bool

class EvaluationScore(BaseModel):
    score: float = Field(description="A float score between 0.0 and 1.0 evaluating the relevance and faithfulness of the context.")
    reasoning: str = Field(description="A concise one-sentence explanation for why this score was given.")

class SelfLearningAgent:
    def __init__(self, initial_eps=0.5, min_eps=0.05, decay_rate=0.005):
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.1)
        self.creative_llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.7)
        self.eval_llm = self.llm.with_structured_output(EvaluationScore)
        
        try:
            self.retriever = RetrievalStrategies()
        except FileNotFoundError:
            logger.warning("Database indices missing. Make sure to run data_ingestion.py first.")
            self.retriever = None
            
        self.initial_eps = initial_eps
        self.min_eps = min_eps
        self.decay_rate = decay_rate
        self.q_table = self._load_q_table()
        self.interaction_count = self._load_interaction_count()
        self.eps = self._calculate_epsilon()
        self.memory = MemorySaver()
        
        self.cache_store = Chroma(
            collection_name="semantic_cache",
            embedding_function=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
            persist_directory="database/cache_db"
        )
        
        self.graph = self._build_graph()

    def _load_q_table(self):
        try:
            with open(Q_TABLE_FILE, "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            logger.info("Initializing multi-armed bandit Q-table...")
            import os
            os.makedirs("database", exist_ok=True)
            return {
                q_type: {s: 0.5 for s in STRATEGIES}
                for q_type in ["factual", "analytical", "creative", "comparison"]
            }

    def _save_q_table(self):
        with open(Q_TABLE_FILE, "w") as f:
            json.dump(self.q_table, f, indent=4)
            
    def _load_interaction_count(self):
        try:
            with open("database/interaction_count.json", "r") as f:
                return json.load(f).get("count", 0)
        except (FileNotFoundError, json.JSONDecodeError):
            return 0
            
    def _save_interaction_count(self):
        with open("database/interaction_count.json", "w") as f:
            json.dump({"count": self.interaction_count}, f)
            
    def _calculate_epsilon(self):
        return max(self.min_eps, self.initial_eps * math.exp(-self.decay_rate * self.interaction_count))

    def classify_query(self, state: AgentState):
        prompt = """Classify the following medical query into exactly one of these categories:
- factual: Asking for a specific fact (e.g., "what causes inflation").
- analytical: Asking for reasoning or explanation (e.g., "why is diabetes linked to heart disease?").
- creative: Asking for generation or brainstorming.
- comparison: Asking to compare two or more things.

Output ONLY the category name in lowercase.
Query: {query}"""
        try:
            raw = self.llm.invoke(PromptTemplate.from_template(prompt).format(query=state["query"])).content
            result = raw.strip().lower().strip('"\' .*')
        except Exception as e:
            logger.error(f"Classification failed: {e}")
            result = "factual"
        if result not in ["factual", "analytical", "creative", "comparison"]:
            for cat in ["factual", "analytical", "creative", "comparison"]:
                if cat in result:
                    result = cat
                    break
            else:
                result = "factual"
        logger.info(f"CLASSIFIER: Typed as '{result}'")
        return {"query_type": result}

    def route_query(self, state: AgentState):
        q_type = state["query_type"]
        self.eps = self._calculate_epsilon()
        
        if random.random() < self.eps:
            strategy = random.choice(STRATEGIES)
            logger.info(f"ROUTER [Explore | eps={self.eps:.2f}]: Randomly selecting '{strategy}' for '{q_type}'")
        else:
            strategy = max(self.q_table[q_type], key=self.q_table[q_type].get)
            logger.info(f"ROUTER [Exploit | eps={self.eps:.2f}]: Choosing highest Q-value '{strategy}' for '{q_type}'")
        return {"chosen_strategy": strategy}

    def retrieve_context(self, state: AgentState):
        if not self.retriever:
            return {"retrieved_docs": []}
            
        strategy = state["chosen_strategy"]
        logger.info(f"RETRIEVAL ENGINE: Activating strategy -> {strategy}")
        try:
            docs = self.retriever.retrieve(state["query"], strategy)
        except Exception as e:
            logger.error(f"Retrieval failed with strategy '{strategy}': {e}. Falling back to sparse.")
            try:
                docs = self.retriever.sparse(state["query"])
            except Exception:
                docs = []
        return {"retrieved_docs": docs}

    def evaluate_retrieval(self, state: AgentState):
        retrieved = state.get("retrieved_docs", [])
        
        if not retrieved:
            logger.warning("EVALUATOR: No documents retrieved. Score defaults to 0.0.")
            return {"eval_score": 0.0, "eval_rubric": "No documents were retrieved for this query."}
        
        docs_text = "\n\n".join([d.page_content for d in retrieved])
        prompt = """You are an expert AI evaluator grading a retrieval system for a medical chatbot.
Analyze the following retrieved context against the user's query. Provide a single float score between 0.0 and 1.0 based on these strict criteria:
0.0 - 0.2: Completely irrelevant or potentially harmful medical hallucination if used.
0.3 - 0.5: Tangentially related, but missing the core answer. 
0.6 - 0.8: Good context, provides a partial answer or strong clues.
0.9 - 1.0: Perfect context, contains exact verifiable facts to entirely answer the query.

Query: {query}
Retrieved Context:
{docs}"""
        
        try:
            evaluation = self.eval_llm.invoke(PromptTemplate.from_template(prompt).format(query=state["query"], docs=docs_text))
            score = max(0.0, min(1.0, evaluation.score))
            rubric_reason = evaluation.reasoning
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            score = 0.5
            rubric_reason = "Evaluation failed, defaulting to 0.5."
            
        logger.info(f"EVALUATOR: Scored context at {score}. Reason: {rubric_reason}")
        return {"eval_score": score, "eval_rubric": rubric_reason}

    def policy_learner(self, state: AgentState):
        q_type = state["query_type"]
        strategy = state["chosen_strategy"]
        score = state["eval_score"]
        
        alpha = 0.15 
        current_q = self.q_table[q_type][strategy]
        self.q_table[q_type][strategy] = round((1 - alpha) * current_q + alpha * score, 4)
        self._save_q_table()
        
        self.interaction_count += 1
        self._save_interaction_count()
        
        logger.info(f"POLICY LEARNER: Q-Table updated for state='{q_type}', action='{strategy}' -> New Q-Value: {self.q_table[q_type][strategy]}")
        return {}

    def rewrite_query(self, state: AgentState):
        """Resolves conversational follow-ups into standalone queries using chat history."""
        chat_history = state.get("chat_history") or []
        
        if not chat_history:
            logger.info("REWRITER: No history, passing query through unchanged.")
            return {"query": state["query"]}
        
        recent = chat_history[-4:]
        history_lines = []
        for msg in recent:
            if isinstance(msg, HumanMessage):
                history_lines.append(f"User: {msg.content}")
            elif isinstance(msg, AIMessage):
                history_lines.append(f"Assistant: {msg.content}")
        history_text = "\n".join(history_lines)
        
        prompt = (
            "Given the chat history and the current user query, rewrite the current query "
            "to be a fully standalone medical query. If the user is asking a conversational/meta "
            "question (e.g., 'What did I ask?', 'Hello'), just output the user's exact query.\n\n"
            f"Chat History:\n{history_text}\n\n"
            f"Current Query: {state['query']}\n\n"
            "Output ONLY the standalone query."
        )
        
        try:
            standalone_query = self.creative_llm.invoke(prompt).content.strip()
            logger.info(f"REWRITER: '{state['query']}' → '{standalone_query}'")
        except Exception as e:
            logger.error(f"Query rewrite failed: {e}")
            standalone_query = state["query"]
        
        return {"query": standalone_query}

    def check_semantic_cache(self, state: AgentState):
        """Short-circuits the pipeline if a semantically similar query was already answered."""
        try:
            results = self.cache_store.similarity_search_with_score(state["query"], k=1)
        except Exception as e:
            logger.warning(f"SEMANTIC CACHE: Lookup failed: {e}")
            return {"cache_hit": False}
        
        if results:
            doc, distance = results[0]
            if distance < 0.3:
                cached_answer = doc.metadata.get("answer", "")
                if cached_answer:
                    logger.info(f"SEMANTIC CACHE HIT (distance={distance:.3f}): Returning cached answer.")
                    
                    chat_history = list(state.get("chat_history") or [])
                    chat_history.append(HumanMessage(content=state["query"]))
                    chat_history.append(AIMessage(content=cached_answer))
                    
                    return {
                        "answer": cached_answer,
                        "chat_history": chat_history,
                        "cache_hit": True
                    }
        
        logger.info("SEMANTIC CACHE MISS: Proceeding with full pipeline.")
        return {"cache_hit": False}

    def generate_answer(self, state: AgentState):
        docs_text = "\n\n".join([d.page_content for d in state["retrieved_docs"]])
        
        history_block = ""
        chat_history = state.get("chat_history") or []
        if chat_history:
            recent = chat_history[-4:]
            history_lines = []
            for msg in recent:
                if isinstance(msg, HumanMessage):
                    history_lines.append(f"User: {msg.content}")
                elif isinstance(msg, AIMessage):
                    history_lines.append(f"Assistant: {msg.content}")
            if history_lines:
                history_block = "Previous Conversation:\n" + "\n".join(history_lines) + "\n\n"
        
        prompt = """As an advanced medical AI, follow these rules strictly:
- If the user is asking a direct conversational meta-question referring to the Previous Conversation (e.g., 'What did I ask?', 'Summarize what you just said'), you may ignore the Context and answer directly using the Previous Conversation.
- For all other medical questions, utilize ONLY the provided semantic Context from our medical knowledge graph.
- If the context lacks sufficient information, clearly state that the system cannot verify the answer.
- Be precise, empathetic, and objective.

{history}Query: {query}
Context:
{docs}"""
        answer = self.llm.invoke(
            PromptTemplate.from_template(prompt).format(
                history=history_block,
                query=state["query"],
                docs=docs_text
            )
        ).content.strip()
        
        updated_history = list(chat_history)
        updated_history.append(HumanMessage(content=state["query"]))
        updated_history.append(AIMessage(content=answer))
        
        try:
            self.cache_store.add_texts(
                texts=[state["query"]],
                metadatas=[{"answer": answer}]
            )
            logger.info("SEMANTIC CACHE: Stored new answer for future lookups.")
        except Exception as e:
            logger.warning(f"SEMANTIC CACHE: Failed to store: {e}")
        
        return {"answer": answer, "chat_history": updated_history}

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        
        workflow.add_node("rewrite", self.rewrite_query)
        workflow.add_node("check_cache", self.check_semantic_cache)
        workflow.add_node("classify", self.classify_query)
        workflow.add_node("route", self.route_query)
        workflow.add_node("retrieve", self.retrieve_context)
        workflow.add_node("evaluate", self.evaluate_retrieval)
        workflow.add_node("learn", self.policy_learner)
        workflow.add_node("generate", self.generate_answer)
        
        workflow.set_entry_point("rewrite")
        workflow.add_edge("rewrite", "check_cache")
        workflow.add_conditional_edges(
            "check_cache",
            lambda state: END if state.get("cache_hit") else "classify",
            {END: END, "classify": "classify"}
        )
        workflow.add_edge("classify", "route")
        workflow.add_edge("route", "retrieve")
        workflow.add_edge("retrieve", "evaluate")
        workflow.add_edge("evaluate", "learn")
        workflow.add_edge("learn", "generate")
        workflow.add_edge("generate", END)
        
        return workflow.compile(checkpointer=self.memory)

    def run(self, query: str, thread_id: str = "session_1"):
        config = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke({"query": query}, config=config)
        return result
