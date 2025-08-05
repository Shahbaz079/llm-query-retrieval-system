#!/usr/bin/env python3
"""
Test the hackrx/run endpoint with a different document and questions
"""
import requests
import json
import time

# Test with a different document URL (using a sample PDF)
test_request = {
    "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D",
    "questions": [
        "What is the main topic of this document?",
        "What are the key sections mentioned?",
        "Is this a technical document or a general document?",
        "What format is this document in?",
        "Are there any specific requirements mentioned?"
    ],
}

def test_hackrx_endpoint():
    """Test the hackrx/run endpoint with different document and questions."""
    print("=== Testing HackRx Endpoint with Different Document ===\n")
    
    # API endpoint
    url = "http://localhost:8000/api/v1/hackrx/run"
    
    # Headers
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": "Bearer 8928362b0dc566960df68a819f333ba8c87cf7ce3e05359b53dfee56cfd39911"
    }
    
    try:
        print("Sending request to hackrx/run endpoint...")
        print(f"URL: {url}")
        print(f"Questions: {len(test_request['questions'])} questions")
        print(f"Document: {test_request['documents']}")
        print()
        
        start_time = time.time()
        response = requests.post(url, headers=headers, json=test_request, timeout=300)
        end_time = time.time()
        
        print(f"Status Code: {response.status_code}")
        print(f"Response Time: {end_time - start_time:.2f}s")
        
        if response.status_code == 200:
            result = response.json()
            print("\n✅ Test successful!")
            print(f"Processing Time: {result.get('processing_time', 0):.2f}s")
            print(f"Documents Processed: {result.get('documents_processed', 0)}")
            print(f"Model Used: {result.get('model_used', 'unknown')}")
            print(f"Answers Generated: {len(result.get('answers', []))}")
            
            # Show all answers
            print("\n📋 All Answers:")
            for i, answer in enumerate(result.get('answers', [])):
                print(f"\n{'='*60}")
                print(f"Question {i+1}: {answer.get('question', 'N/A')}")
                print(f"Answer: {answer.get('answer', 'N/A')}")
                print(f"Confidence: {answer.get('confidence', 0):.2f}")
                print(f"Conditions: {answer.get('conditions', 'N/A')}")
                print(f"Reasoning: {answer.get('reasoning', 'N/A')}")
                print(f"Supporting Clauses: {len(answer.get('supporting_clauses', []))}")
                
                # Show supporting clauses if any
                if answer.get('supporting_clauses'):
                    print("Supporting Clauses:")
                    for j, clause in enumerate(answer.get('supporting_clauses', [])[:2]):  # Show first 2
                        print(f"  {j+1}. {clause.get('text', 'N/A')[:100]}...")
                        print(f"     Similarity: {clause.get('similarity_score', 0):.3f}")
                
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

def test_with_text_document():
    """Test with a simple text document."""
    print("\n=== Testing with Text Document ===\n")
    
    text_request = {
        "documents": "https://raw.githubusercontent.com/octocat/Hello-World/master/README",
        "questions": [
            "What is this document about?",
            "Who created this document?",
            "What is the main message?"
        ],
        "model": "llama3-8b-8192",
        "max_results": 2
    }
    
    url = "http://localhost:8000/api/v1/hackrx/run"
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json"
    }
    
    try:
        print("Testing with text document...")
        start_time = time.time()
        response = requests.post(url, headers=headers, json=text_request, timeout=120)
        end_time = time.time()
        
        print(f"Status Code: {response.status_code}")
        print(f"Response Time: {end_time - start_time:.2f}s")
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Text document test successful!")
            print(f"Answers: {len(result.get('answers', []))}")
            
            for i, answer in enumerate(result.get('answers', [])):
                print(f"\nQ{i+1}: {answer.get('question')}")
                print(f"A{i+1}: {answer.get('answer')}")
                print(f"Confidence: {answer.get('confidence', 0):.2f}")
        else:
            print(f"❌ Error: {response.text}")
            
    except Exception as e:
        print(f"❌ Text document test error: {e}")

def main():
    """Run all tests."""
    print("🚀 HackRx Endpoint Test Suite\n")
    
    # Test health first
    test_health_endpoint()
    
    # Test with PDF document
    test_hackrx_endpoint()
    
    # Test with text document
    test_with_text_document()
    
    print("\n" + "="*60)
    print("All tests completed!")

if __name__ == "__main__":
    main() 