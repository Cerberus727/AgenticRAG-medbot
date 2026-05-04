import os
from dotenv import load_dotenv
load_dotenv()
from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json
from agent import SelfLearningAgent
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Self-Learning Agentic RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    agent = SelfLearningAgent()
except Exception as e:
    logger.error(f"Failed to initialize agent: {e}")
    agent = None

class QueryRequest(BaseModel):
    query: str
    thread_id: str = "session_default"

@app.get("/")
def health_check():
    return {"status": "ok", "agent_loaded": agent is not None}

@app.post("/chat")
def chat(request: QueryRequest):
    if not agent:
        return {"error": "Agent not initialized. Did you run data_ingestion.py?"}
    
    try:
        result = agent.run(request.query, request.thread_id)
    except Exception as e:
        logger.error(f"Agent run failed: {e}")
        return {"error": f"Agent processing failed: {str(e)}"}
    
    return {
        "query_type": result.get("query_type", "unknown"),
        "chosen_strategy": result.get("chosen_strategy", "unknown"),
        "eval_score": result.get("eval_score", 0.0),
        "eval_rubric": result.get("eval_rubric", ""),
        "answer": result.get("answer", "No answer generated."),
        "epsilon": agent.eps,
        "docs_count": len(result.get("retrieved_docs", []))
    }

@app.get("/stats")
def get_stats():
    if not agent:
        return {"error": "Agent not initialized"}
        
    try:
        with open("database/q_table.json", "r") as f:
            q_table = json.load(f)
    except FileNotFoundError:
        q_table = {}
        
    return {
        "q_table": q_table,
        "epsilon": agent.eps,
        "interaction_count": agent.interaction_count
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
