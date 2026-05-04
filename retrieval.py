import re
import pickle
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from rank_bm25 import BM25Okapi
from langchain.globals import set_llm_cache
from langchain_community.cache import SQLiteCache

set_llm_cache(SQLiteCache(database_path="database/.langchain.db"))

DB_DIR = Path("database")
CHROMA_PATH = str(DB_DIR / "chroma_db")
BM25_PATH = str(DB_DIR / "bm25_index.pkl")
COLLECTION_NAME = "medical_kb"

def tokenize(text: str):
    return re.findall(r'\w+', text.lower())

class RetrievalStrategies:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0.0)
        
        with open(BM25_PATH, "rb") as f:
            self.bm25, self.docs = pickle.load(f)
            
        self.vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings
        )

    def dense(self, query: str, k=5):
        """Standard vector search using cosine similarity."""
        return self.vectorstore.similarity_search(query, k=k)

    def sparse(self, query: str, k=5):
        """BM25 keyword matching with regex tokenizer."""
        tokenized_query = tokenize(query)
        docs_scores = self.bm25.get_scores(tokenized_query)
        top_k_indices = np.argsort(docs_scores)[::-1][:k]
        return [self.docs[i] for i in top_k_indices]

    def hyde(self, query: str, k=5):
        """Hypothetical Document Embeddings."""
        prompt = f"Please write a comprehensive, factual medical paragraph answering the following query:\n{query}"
        hypothetical_doc = self.llm.invoke(prompt).content
        return self.vectorstore.similarity_search(hypothetical_doc, k=k)

    def step_back(self, query: str, k=5):
        """Rewrites the query at a higher abstraction level while retaining core medical entities."""
        prompt = (
            "You are a medical search assistant. Step back from the following detailed query "
            "and write a more general, high-level medical concept query. "
            "CRITICAL: You must retain the core medical condition, drug, or procedure mentioned "
            "in the original query. Do not over-generalize to the point of losing the subject. "
            f"Original Query: {query} "
            "Output ONLY the rewritten query."
        )
        general_query = self.llm.invoke(prompt).content
        return self.vectorstore.similarity_search(general_query, k=k)

    def hybrid(self, query: str, k=5, alpha=0.5):
        """BM25 + Dense with Reciprocal Rank Fusion."""
        dense_results = self.vectorstore.similarity_search_with_score(query, k=k*2)
        sparse_results = self.sparse(query, k=k*2)
        
        doc_scores = {}
        
        for rank, (doc, _) in enumerate(dense_results):
            doc_id = doc.page_content
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"doc": doc, "score": 0.0}
            doc_scores[doc_id]["score"] += 1.0 / (60 + rank)
            
        for rank, doc in enumerate(sparse_results):
            doc_id = doc.page_content
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"doc": doc, "score": 0.0}
            doc_scores[doc_id]["score"] += 1.0 / (60 + rank)
            
        sorted_docs = sorted(doc_scores.values(), key=lambda x: x["score"], reverse=True)
        return [x["doc"] for x in sorted_docs[:k]]

    def retrieve(self, query: str, strategy: str, k=5):
        if strategy == "dense":
            return self.dense(query, k)
        elif strategy == "sparse":
            return self.sparse(query, k)
        elif strategy == "hyde":
            return self.hyde(query, k)
        elif strategy == "step-back":
            return self.step_back(query, k)
        elif strategy == "hybrid":
            return self.hybrid(query, k)
        else:
            return self.dense(query, k)
