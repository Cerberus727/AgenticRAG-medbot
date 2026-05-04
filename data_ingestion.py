import os
import re
import sys
import pickle
import logging
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

DB_DIR = Path("database")
DB_DIR.mkdir(exist_ok=True)

CHROMA_PATH = str(DB_DIR / "chroma_db")
BM25_PATH = str(DB_DIR / "bm25_index.pkl")
COLLECTION_NAME = "medical_kb"

def tokenize(text: str):
    return re.findall(r'\w+', text.lower())

def embed_and_store(docs):
    logger.info("Initializing local HuggingFace embeddings (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    logger.info("Embedding and indexing documents into Chroma Vector Store...")
    
    BATCH_SIZE = 250
    vectorstore = None
    
    for i in range(0, len(docs), BATCH_SIZE):
        batch = docs[i:i + BATCH_SIZE]
        batch_num = (i // BATCH_SIZE) + 1
        total_batches = (len(docs) + BATCH_SIZE - 1) // BATCH_SIZE
        logger.info(f"  Processing batch {batch_num}/{total_batches} ({len(batch)} chunks)...")
        
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                batch,
                embeddings,
                persist_directory=CHROMA_PATH,
                collection_name=COLLECTION_NAME
            )
        else:
            vectorstore.add_documents(batch)
    
    logger.info(f"Success: Dense Vectors stored in Chroma ({CHROMA_PATH}).")
    return vectorstore

def build_bm25(docs):
    logger.info("Building Sparse BM25 Keyword Index...")
    tokenized_corpus = [tokenize(doc.page_content) for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    
    with open(BM25_PATH, "wb") as f:
        pickle.dump((bm25, docs), f)
    logger.info("Success: BM25 Dictionary Index saved to disk.")

def main():
    pdf_path = "The-Gale-Encyclopedia-of-Medicine-3rd-Edition-staibabussalamsula.ac_.id_.pdf"
    if not os.path.exists(pdf_path):
        logger.error(f"Encyclopedia PDF not found at {pdf_path}")
        sys.exit(1)

    logger.info(f"Loading Encyclopedia PDF from {pdf_path}. This may take a while...")
    try:
        loader = PyMuPDFLoader(pdf_path)
        documents = loader.load()
        logger.info(f"Successfully loaded {len(documents)} pages from the Encyclopedia.")
    except Exception as e:
        logger.error(f"Failed to load PDF: {e}")
        sys.exit(1)
        
    logger.info("Chunking document pages into semantic fragments...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500, 
        chunk_overlap=200, 
        separators=["\n\n", "\n", ".", " "]
    )
    split_docs = text_splitter.split_documents(documents)
    logger.info(f"Chunking complete: {len(split_docs)} semantic document fragments created.")

    embed_and_store(split_docs)
    build_bm25(split_docs)
    
    logger.info("Data ingestion and indexing pipeline complete! System is ready.")

if __name__ == "__main__":
    main()
