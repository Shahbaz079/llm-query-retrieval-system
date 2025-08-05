#!/usr/bin/env python3
"""
Test Groq API - Very cheap and fast alternative
"""

import requests
import json
import time
from typing import Dict, Any

# Groq API endpoint
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# Groq models
MODELS = {
    "llama3-8b": "llama3-8b-8192",
    "llama3-70b": "llama3-70b-8192",
    "mixtral-8x7b": "mixtral-8x7b-32768",
    "gemma-7b": "gemma-7b-it"
}

def test_groq_model(model_id: str, api_key: str) -> Dict[str, Any]:
    """Test a Groq model with document analysis."""
    print(f"\n🧪 Testing {model_id}...")
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # Document analysis prompt
    messages = [
        {
            "role": "system",
            "content": "You are an expert document analyst. Analyze insurance and legal documents to answer questions accurately."
        },
        {
            "role": "user", 
            "content": """Analyze this insurance policy clause and answer the question:

Clause: "Coverage for knee surgery is provided under the following conditions: (1) Pre-authorization is required from the insurance company, (2) The surgery must be performed by a network provider, (3) A 30-day waiting period applies after policy start date."

Question: Does this policy cover knee surgery? What are the conditions?

Please provide a structured answer with: (1) Yes/No answer, (2) List of conditions, (3) Reasoning."""
        }
    ]
    
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 300
    }
    
    try:
        start_time = time.time()
        response = requests.post(
            GROQ_API_URL,
            headers=headers,
            json=payload,
            timeout=30
        )
        end_time = time.time()
        
        print(f"   Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            response_text = result['choices'][0]['message']['content']
            
            return {
                "model": model_id,
                "status": "success",
                "response": response_text,
                "response_time": end_time - start_time,
                "quality": "good" if len(response_text) > 50 else "poor"
            }
        else:
            error_text = response.text
            print(f"   Error: {error_text}")
            return {
                "model": model_id,
                "status": "error",
                "error": f"HTTP {response.status_code}: {error_text}",
                "response_time": end_time - start_time
            }
            
    except Exception as e:
        print(f"   Exception: {e}")
        return {
            "model": model_id,
            "status": "error",
            "error": str(e),
            "response_time": 0
        }

def main():
    """Test all Groq models and show results."""
    print("=== Groq API Testing ===\n")
    
    # Get API key
    api_key = input("Enter your Groq API key (or press Enter to skip): ").strip()
    
    if not api_key:
        print("❌ API key required")
        print("\nTo get a Groq API key:")
        print("1. Go to https://console.groq.com/")
        print("2. Sign up for free account")
        print("3. Get your API key from the console")
        print("4. Groq is very cheap: ~$0.0001 per 1K tokens")
        return
    
    print(f"\n🔑 Testing with API key: {api_key[:10]}...")
    
    results = []
    
    # Test each model
    for model_name, model_id in MODELS.items():
        result = test_groq_model(model_id, api_key)
        results.append(result)
        
        # Add delay to avoid rate limits
        time.sleep(2)
    
    # Show results
    print("\n" + "="*50)
    print("📊 TEST RESULTS")
    print("="*50)
    
    successful_models = []
    
    for result in results:
        print(f"\n🔍 {result['model']}:")
        print(f"   Status: {result['status']}")
        
        if result['status'] == 'success':
            print(f"   Response Time: {result['response_time']:.2f}s")
            print(f"   Quality: {result['quality']}")
            print(f"   Response: {result['response'][:200]}...")
            successful_models.append(result['model'])
        else:
            print(f"   Error: {result['error']}")
    
    # Recommendations
    print("\n" + "="*50)
    print("💡 RECOMMENDATIONS")
    print("="*50)
    
    if successful_models:
        print(f"✅ Working models: {', '.join(successful_models)}")
        
        # Find best model
        best_model = None
        best_time = float('inf')
        
        for result in results:
            if (result['status'] == 'success' and 
                result['response_time'] < best_time and 
                result['quality'] == 'good'):
                best_model = result['model']
                best_time = result['response_time']
        
        if best_model:
            print(f"🏆 Best model: {best_model}")
            print(f"   Response time: {best_time:.2f}s")
            print(f"   Cost: ~$0.0001 per 1K tokens (very cheap!)")
        else:
            print("⚠️  No models met quality criteria")
    else:
        print("❌ No models worked. Check your API key and internet connection.")
    
    print("\nNext steps:")
    print("1. Choose a working model from above")
    print("2. I'll integrate it into the system")
    print("3. Test with real documents")

if __name__ == "__main__":
    main() 