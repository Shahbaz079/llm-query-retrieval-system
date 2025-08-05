#!/usr/bin/env python3
"""
Test Hugging Face models - Version 3 with definitely available models
"""

import requests
import json
import time
from typing import Dict, Any

# Hugging Face API endpoint
HF_API_URL = "https://api-inference.huggingface.co/models/"

# Models that are definitely available
MODELS = {
    "gpt2": "gpt2",
    "distilgpt2": "distilgpt2"
}

def test_simple_query(model_id: str, api_key: str) -> Dict[str, Any]:
    """Test with a simple query first."""
    print(f"\n🧪 Testing {model_id}...")
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # Simple test prompt
    simple_prompt = "The answer to 2+2 is"
    
    payload = {
        "inputs": simple_prompt,
        "parameters": {
            "max_length": 50,
            "temperature": 0.7,
            "do_sample": True
        }
    }
    
    try:
        start_time = time.time()
        response = requests.post(
            f"{HF_API_URL}{model_id}",
            headers=headers,
            json=payload,
            timeout=30
        )
        end_time = time.time()
        
        print(f"   Status Code: {response.status_code}")
        print(f"   Response Headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            result = response.json()
            response_text = ""
            
            if isinstance(result, list) and len(result) > 0:
                response_text = result[0].get('generated_text', '')
            elif isinstance(result, dict):
                response_text = result.get('generated_text', str(result))
            else:
                response_text = str(result)
            
            return {
                "model": model_id,
                "status": "success",
                "response": response_text,
                "response_time": end_time - start_time,
                "quality": "good" if len(response_text) > 10 else "poor"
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

def test_api_key_validity(api_key: str) -> bool:
    """Test if the API key is valid."""
    print(f"\n🔑 Testing API key validity...")
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # Try a simple model
    payload = {
        "inputs": "Hello"
    }
    
    try:
        response = requests.post(
            f"{HF_API_URL}gpt2",
            headers=headers,
            json=payload,
            timeout=10
        )
        
        print(f"   Status Code: {response.status_code}")
        print(f"   Response: {response.text[:200]}")
        
        if response.status_code == 200:
            print("   ✅ API key is valid!")
            return True
        elif response.status_code == 401:
            print("   ❌ API key is invalid")
            return False
        elif response.status_code == 403:
            print("   ❌ API key lacks permissions")
            return False
        else:
            print(f"   ⚠️  Unexpected status: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"   ❌ Exception: {e}")
        return False

def main():
    """Test API key and models."""
    print("=== Hugging Face API Key Test ===\n")
    
    # Get API key
    api_key = input("Enter your Hugging Face API key: ").strip()
    
    if not api_key:
        print("❌ API key required")
        print("\nTo get a free API key:")
        print("1. Go to https://huggingface.co/")
        print("2. Sign up for free account")
        print("3. Go to Settings → Access Tokens")
        print("4. Create new token with 'Inference API' permission")
        return
    
    print(f"\n🔑 Testing with API key: {api_key[:10]}...")
    
    # First test API key validity
    if not test_api_key_validity(api_key):
        print("\n❌ API key test failed. Please check:")
        print("1. API key is correct")
        print("2. Token has 'Inference API' permission")
        print("3. Account is verified")
        return
    
    print("\n✅ API key is valid! Testing models...")
    
    results = []
    
    # Test each model
    for model_name, model_id in MODELS.items():
        result = test_simple_query(model_id, api_key)
        results.append(result)
        
        # Add delay to avoid rate limits
        time.sleep(3)
    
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
            print(f"   Response: {result['response'][:150]}...")
            successful_models.append(result['model'])
        else:
            print(f"   Error: {result['error']}")
    
    # Recommendations
    print("\n" + "="*50)
    print("💡 RECOMMENDATIONS")
    print("="*50)
    
    if successful_models:
        print(f"✅ Working models: {', '.join(successful_models)}")
        print(f"🏆 Best model: {successful_models[0]}")
    else:
        print("❌ No models worked.")
        print("\nLet's try Groq instead - it's very cheap and reliable!")
        print("Run: python test_groq.py")

if __name__ == "__main__":
    main() 