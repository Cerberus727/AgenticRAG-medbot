import os
import requests
from dotenv import load_dotenv

def test_api():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        print("API Key is missing or set to the placeholder. Please update your .env file.")
        return

    print("Fetching available models from Gemini API...")
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        models = data.get("models", [])
        
        generation_models = [
            m.get("name") for m in models 
            if "generateContent" in m.get("supportedGenerationMethods", []) 
            and "gemini" in m.get("name", "").lower()
        ]
        
        print(f"Found {len(generation_models)} LLM generation models. Testing standard text generation...\n")
        
        for model_name in generation_models:
            print(f"Testing {model_name}... ", end="")
            gen_url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={api_key}"
            payload = {
                "contents": [{"parts": [{"text": "Reply with exactly 'OK'"}]}]
            }
            try:
                res = requests.post(gen_url, json=payload, timeout=10)
                if res.status_code == 200:
                    print("✅ WORKING")
                else:
                    error_msg = res.json().get('error', {}).get('message', res.text)
                    print(f"❌ FAILED ({res.status_code}: {error_msg})")
            except Exception as e:
                print(f"❌ ERROR: {e}")
                
    else:
        print(f"Failed to list models. HTTP Status {response.status_code}")

if __name__ == "__main__":
    test_api()