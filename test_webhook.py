#!/usr/bin/env python3
"""
Test the hackrx/run endpoint with organizers' format
"""
import requests
import json
import time

# Test webhook request (organizers' format)
webhook_request = {
    "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D",
    "questions": [
        "What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?",
        "What is the waiting period for pre-existing diseases (PED) to be covered?",
        "Does this policy cover maternity expenses, and what are the conditions?",
        "What is the waiting period for cataract surgery?",
        "Are the medical expenses for an organ donor covered under this policy?",
        "What is the No Claim Discount (NCD) offered in this policy?",
        "Is there a benefit for preventive health check-ups?",
        "How does the policy define a 'Hospital'?",
        "What is the extent of coverage for AYUSH treatments?",
        "Are there any sub-limits on room rent and ICU charges for Plan A?"
    ],
    "model": "llama3-8b-8192",
    "max_results": 5
}

def test_hackrx_endpoint():
    """Test the hackrx/run endpoint with organizers' format."""
    print("=== Testing HackRx Endpoint ===\n")
    
    # API endpoint (correct organizers' endpoint)
    url = "http://localhost:8000/api/v1/hackrx/run"
    
    # Headers (simulating organizers' request)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": "Bearer 8928362b0dc566960df68a819f333ba8c87cf7ce3e05359b53dfee56cfd39911"
    }
    
    try:
        print("Sending request to organizers' endpoint...")
        print(f"URL: {url}")
        print(f"Questions: {len(webhook_request['questions'])} questions")
        print(f"Document: {webhook_request['documents']}")
        print()
        
        start_time = time.time()
        response = requests.post(url, headers=headers, json=webhook_request, timeout=300)
        end_time = time.time()
        
        print(f"Status Code: {response.status_code}")
        print(f"Response Time: {end_time - start_time:.2f}s")
        
        if response.status_code == 200:
            result = response.json()
            print("\n✅ HackRx test successful!")
            print(f"Processing Time: {result.get('processing_time', 0):.2f}s")
            print(f"Documents Processed: {result.get('documents_processed', 0)}")
            print(f"Model Used: {result.get('model_used', 'unknown')}")
            print(f"Answers Generated: {len(result.get('answers', []))}")
            
            # Show first few answers
            print("\n📋 Sample Answers:")
            for i, answer in enumerate(result.get('answers', [])[:3]):
                print(f"\nQuestion {i+1}: {answer.get('question', 'N/A')}")
                print(f"Answer: {answer.get('answer', 'N/A')}")
                print(f"Confidence: {answer.get('confidence', 0):.2f}")
                print(f"Conditions: {answer.get('conditions', 'N/A')}")
                print(f"Supporting Clauses: {len(answer.get('supporting_clauses', []))}")
                
        else:
            print(f"❌ Error: {response.text}")
            
    except requests.exceptions.Timeout:
        print("❌ Request timed out (5 minutes)")
    except requests.exceptions.ConnectionError:
        print("❌ Connection error - make sure the server is running")
    except Exception as e:
        print(f"❌ Error: {e}")

def test_health_endpoint():
    """Test the health endpoint."""
    print("\n=== Testing Health Endpoint ===\n")
    
    try:
        response = requests.get("http://localhost:8000/api/v1/health", timeout=10)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            health = response.json()
            print("✅ Health check successful!")
            print(f"Status: {health.get('status', 'unknown')}")
            print(f"Model Status: {health.get('model_status', 'unknown')}")
            print(f"Vector DB Status: {health.get('vector_db_status', 'unknown')}")
        else:
            print(f"❌ Health check failed: {response.text}")
            
    except Exception as e:
        print(f"❌ Health check error: {e}")

def main():
    """Run all tests."""
    print("🚀 HackRx Test Suite\n")
    
    # Test health first
    test_health_endpoint()
    
    # Test hackrx endpoint
    test_hackrx_endpoint()
    
    print("\n" + "="*50)
    print("Test completed!")

if __name__ == "__main__":
    main() 