import os
import random
import time
from dotenv import load_dotenv
load_dotenv()
from agent import SelfLearningAgent
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SIMULATION_QUERIES = [
    "What are the diagnostic criteria for type 2 diabetes?",
    "List the common side effects of lisinopril.",
    "What is the standard dosage of ibuprofen for adults?",
    "Which chromosome is linked to Down syndrome?",
    "What is the ICD-10 code for essential hypertension?",
    
    "Why does chronic kidney disease lead to anemia?",
    "Explain the mechanism of action of SSRIs in treating depression.",
    "How does a high sodium diet affect blood pressure over time?",
    "What is the pathophysiological link between obesity and insulin resistance?",
    "Why is early intervention critical in sepsis management?",
    
    "Compare the efficacy of mRNA vaccines versus viral vector vaccines.",
    "What is the difference between MRI and CT scan in diagnosing brain tumors?",
    "Compare metformin and sulfonylureas in terms of weight gain side effects.",
    "Difference between acute and chronic bronchitis.",
    "How does the presentation of a heart attack differ between men and women?",
    
    "Suggest a preliminary differential diagnosis for a patient with sudden chest pain and shortness of breath.",
    "What are some novel approaches to managing treatment-resistant schizophrenia?",
    "Brainstorm potential lifestyle interventions for a patient with newly diagnosed PCOS.",
    "How might AI be used to improve early detection of melanoma?",
    "Design a theoretical diet plan for managing severe GERD."
]

def run_simulation(num_iterations=50):
    logger.info(f"Starting simulation engine for {num_iterations} iterations...")
    
    if not os.getenv("GEMINI_API_KEY"):
        logger.error("GEMINI_API_KEY missing in .env file.")
        return
        
    try:
        agent = SelfLearningAgent(initial_eps=0.8, decay_rate=0.05)
    except Exception as e:
        logger.error(f"Failed to initialize agent: {e}")
        return
        
    for i in range(num_iterations):
        query = random.choice(SIMULATION_QUERIES)
        logger.info(f"--- Iteration {i+1}/{num_iterations} ---")
        logger.info(f"Query: {query}")
        
        start_time = time.time()
        result = agent.run(query, thread_id=f"sim_{i}")
        latency = time.time() - start_time
        
        logger.info(f"Result -> Type: {result.get('query_type')}, Strategy: {result.get('chosen_strategy')}, Score: {result.get('eval_score')}")
        logger.info(f"Latency: {latency:.2f}s | Epsilon: {agent.eps:.3f}")
        time.sleep(2)
        
    logger.info("Simulation complete! Q-Table has been updated.")

if __name__ == "__main__":
    run_simulation(20)
