import os
import requests
from typing import List, Dict, Any

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama3-8b-8192"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

class GroqClient:
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key =api_key or  GROQ_API_KEY
        self.model = model or GROQ_MODEL
        self.api_url = GROQ_API_URL

    def chat_completion(self, messages: List[Dict[str, str]], temperature: float = 0.3, max_tokens: int = 400) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        response = requests.post(self.api_url, headers=headers, json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content']
        else:
            raise RuntimeError(f"Groq API error: {response.status_code} {response.text}")

groq_client = GroqClient()