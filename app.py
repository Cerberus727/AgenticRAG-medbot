import streamlit as st
import pandas as pd
import json
import os
from agent import SelfLearningAgent
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Self-Learning Medical RAG Agent", layout="wide")

st.title("🧠 Self-Learning Medical RAG Agent")
st.markdown("""
This system uses **Contextual Bandits (ε-greedy)** to learn the best retrieval strategy 
for different types of medical queries.
""")

if "agent" not in st.session_state:
    if os.path.exists("database/qdrant_db") and os.path.exists("database/bm25_index.pkl") and os.getenv("GEMINI_API_KEY"):
        st.session_state.agent = SelfLearningAgent(eps=0.2)
    else:
        st.warning("Please setup your environment variables (.env) and run `data_ingestion.py` in your terminal first.")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Ask a Medical Question")
    
    query = st.text_input("Enter your query:", "What are the common symptoms of Type 2 Diabetes?")
    
    if st.button("Search & Learn") and "agent" in st.session_state:
        with st.spinner("Processing..."):
            result = st.session_state.agent.run(query)
            
            st.success("Complete!")
            
            # Show thought process
            with st.expander("Agent Thought Process", expanded=True):
                st.write(f"**1. Classification:** The query was typed as `{result['query_type']}`")
                st.write(f"**2. Routing:** Selected retrieval strategy: `{result['chosen_strategy']}`")
                st.write(f"**3. Retrieval:** Found {len(result['retrieved_docs'])} contexts.")
                st.write(f"**4. Evaluation:** The internal LLM judge scored this retrieval context at `{result['eval_score']}`/1.0. Reason: _{result['eval_rubric']}_")
                st.write("**5. Learning:** Bellman approximation updated Q-Table.")
            
            st.subheader("Generated Answer")
            st.write(result['answer'])

with col2:
    st.subheader("Agent's Brain (Q-Table)")
    st.write("Higher values indicate the agent prefers this strategy for this query type.")
    
    try:
        with open("database/q_table.json", "r") as f:
            q_table = json.load(f)
            df = pd.DataFrame(q_table).T
            st.dataframe(df.style.background_gradient(cmap="Blues", axis=1))
    except FileNotFoundError:
        st.write("Initializing brain... Please run `python data_ingestion.py` in your terminal to begin.")

st.markdown("---")
st.markdown("### How to run the backend:")
st.code("python data_ingestion.py", language="bash")
st.markdown("This will programmatically fetch 1,000 PubMed abstracts and initialize the Qdrant DB and BM25 local indices.")
