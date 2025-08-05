#!/usr/bin/env python3
"""
Test script for HackRx LLM Query System
Run this to verify the system is working correctly.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

# Add the app directory to the path
sys.path.append(str(Path(__file__).parent / "app"))

from app.schemas import QueryRequest, DocumentInput, DocumentType
from app.parser import QueryParser, DocumentPreprocessor
from app.embedder import DocumentEmbedder, QueryEmbedder, embedding_manager
from app.retriever import VectorRetriever, ClauseRetriever
from app.evaluator import ClauseEvaluator


async def test_system():
    """Test the complete system with sample data."""
    print("🧪 Testing HackRx LLM Query System...")
    
    # Check OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY environment variable not set!")
        print("Please set your OpenAI API key:")
        print("export OPENAI_API_KEY='your-api-key-here'")
        return False
    
    try:
        # Sample test data
        test_documents = [
            DocumentInput(
                content="""
                HEALTH INSURANCE POLICY - 2024
                
                COVERAGE SECTION
                This policy provides comprehensive health coverage for eligible members.
                
                SURGICAL BENEFITS
                Knee surgery is covered after a 24-month waiting period from the policy start date.
                All surgical procedures require pre-authorization from the insurance provider.
                Maximum coverage for knee surgery is $25,000 per procedure.
                
                MATERNITY BENEFITS
                Maternity benefits are available after a 12-month waiting period.
                Coverage includes prenatal care, delivery, and postnatal care.
                Maximum maternity benefit is $15,000 per pregnancy.
                
                PRESCRIPTION DRUGS
                Generic drugs are covered at 80% after deductible.
                Brand name drugs require prior authorization.
                Specialty drugs have a separate deductible of $500.
                
                DENTAL COVERAGE
                Basic dental procedures are covered at 50%.
                Major dental work requires a 6-month waiting period.
                Orthodontics are not covered under this policy.
                
                VISION BENEFITS
                Annual eye exam is covered at 100%.
                Glasses and contacts are covered up to $200 annually.
                Laser eye surgery is not covered.
                """,
                file_type=DocumentType.TXT,
                metadata={"document_id": "test_policy_2024", "category": "insurance"}
            )
        ]
        
        test_questions = [
            "Does this policy cover knee surgery?",
            "What is the waiting period for maternity benefits?",
            "How much coverage is provided for prescription drugs?",
            "Are dental procedures covered?",
            "What vision benefits are included?"
        ]
        
        print("📄 Processing test documents...")
        
        # Test document preprocessing
        preprocessor = DocumentPreprocessor()
        chunks = preprocessor.preprocess_documents(test_documents)
        print(f"✅ Created {len(chunks)} document chunks")
        
        # Test embedding
        print("🔢 Generating embeddings...")
        embedder = DocumentEmbedder(embedding_manager)
        embedding_result = await embedder.embed_documents(chunks)
        print(f"✅ Generated {len(embedding_result['embeddings'])} embeddings")
        
        # Test vector indexing
        print("🔍 Building vector index...")
        retriever = VectorRetriever()
        retriever.build_index(
            embedding_result["embeddings"],
            embedding_result["texts"],
            embedding_result["metadata"]
        )
        print("✅ Vector index built successfully")
        
        # Test query processing
        print("❓ Processing test queries...")
        query_parser = QueryParser()
        clause_retriever = ClauseRetriever(retriever)
        clause_evaluator = ClauseEvaluator()
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n--- Question {i}: {question} ---")
            
            # Parse query
            parsed_query = await query_parser.parse_query(question)
            print(f"Intent: {parsed_query.get('intent')}")
            print(f"Primary Entity: {parsed_query.get('primary_entity')}")
            
            # Embed query
            query_embedding = embedding_manager.get_single_embedding(question)
            
            # Retrieve clauses
            clauses = await clause_retriever.retrieve_clauses(question, query_embedding, top_k=3)
            print(f"Retrieved {len(clauses)} relevant clauses")
            
            # Evaluate clauses
            answer = await clause_evaluator.evaluate_clauses(question, clauses, parsed_query)
            print(f"Answer: {answer.answer}")
            print(f"Confidence: {answer.confidence:.2f}")
            if answer.conditions:
                print(f"Conditions: {answer.conditions}")
        
        print("\n🎉 All tests completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_api_endpoints():
    """Test API endpoints without requiring OpenAI API."""
    print("\n🌐 Testing API endpoints...")
    
    try:
        from app.main import app
        from fastapi.testclient import TestClient
        
        client = TestClient(app)
        
        # Test root endpoint
        response = client.get("/")
        assert response.status_code == 200
        print("✅ Root endpoint working")
        
        # Test ping endpoint
        response = client.get("/ping")
        assert response.status_code == 200
        print("✅ Ping endpoint working")
        
        # Test health endpoint
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        print("✅ Health endpoint working")
        
        # Test stats endpoint
        response = client.get("/api/v1/stats")
        assert response.status_code == 200
        print("✅ Stats endpoint working")
        
        print("🎉 All API endpoints working!")
        return True
        
    except Exception as e:
        print(f"❌ API test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("🚀 HackRx LLM Query System - Test Suite")
    print("=" * 50)
    
    # Test API endpoints first (no API key required)
    api_success = test_api_endpoints()
    
    # Test full system (requires API key)
    system_success = asyncio.run(test_system())
    
    print("\n" + "=" * 50)
    if api_success and system_success:
        print("🎉 All tests passed! System is ready to use.")
        print("\nTo start the server:")
        print("cd llm_query_system")
        print("uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload")
        print("\nThen visit: http://localhost:8000/docs")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main() 