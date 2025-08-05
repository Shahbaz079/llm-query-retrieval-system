#!/usr/bin/env python3
"""
Basic system test without OpenAI API key
"""

import sys
import os

def test_imports():
    """Test that all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import fastapi
        print("✓ FastAPI imported successfully")
    except ImportError as e:
        print(f"✗ FastAPI import failed: {e}")
        return False
    
    try:
        import uvicorn
        print("✓ Uvicorn imported successfully")
    except ImportError as e:
        print(f"✗ Uvicorn import failed: {e}")
        return False
    
    try:
        import pydantic
        print("✓ Pydantic imported successfully")
    except ImportError as e:
        print(f"✗ Pydantic import failed: {e}")
        return False
    
    try:
        import openai
        print("✓ OpenAI imported successfully")
    except ImportError as e:
        print(f"✗ OpenAI import failed: {e}")
        return False
    
    try:
        import faiss
        print("✓ FAISS imported successfully")
    except ImportError as e:
        print(f"✗ FAISS import failed: {e}")
        return False
    
    try:
        import pdfplumber
        print("✓ PDFPlumber imported successfully")
    except ImportError as e:
        print(f"✗ PDFPlumber import failed: {e}")
        return False
    
    try:
        import numpy
        print("✓ NumPy imported successfully")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✓ Scikit-learn imported successfully")
    except ImportError as e:
        print(f"✗ Scikit-learn import failed: {e}")
        return False
    
    return True

def test_app_structure():
    """Test that the app structure is correct"""
    print("\nTesting app structure...")
    
    # Check if app directory exists
    if not os.path.exists("app"):
        print("✗ app directory not found")
        return False
    print("✓ app directory exists")
    
    # Check if main app files exist
    required_files = [
        "app/main.py",
        "app/routes.py", 
        "app/schemas.py",
        "app/utils.py",
        "app/parser.py",
        "app/embedder.py",
        "app/retriever.py",
        "app/evaluator.py"
    ]
    
    for file_path in required_files:
        if not os.path.exists(file_path):
            print(f"✗ {file_path} not found")
            return False
        print(f"✓ {file_path} exists")
    
    return True

def test_schemas():
    """Test that schemas can be imported (without API key)"""
    print("\nTesting schemas...")
    
    try:
        # Temporarily set a dummy API key to avoid the error
        os.environ["OPENAI_API_KEY"] = "dummy_key_for_testing"
        
        from app.schemas import DocumentType, DocumentInput, QueryRequest, QueryResponse
        print("✓ Schemas imported successfully")
        
        # Test creating a simple schema
        doc_input = DocumentInput(
            content="Test document content",
            file_type=DocumentType.TXT,
            metadata={"source": "test"}
        )
        print("✓ DocumentInput schema works")
        
        return True
    except Exception as e:
        print(f"✗ Schema test failed: {e}")
        return False

def main():
    """Run all basic tests"""
    print("=== Basic System Test ===\n")
    
    # Test imports
    if not test_imports():
        print("\n❌ Import tests failed")
        return False
    
    # Test app structure
    if not test_app_structure():
        print("\n❌ App structure tests failed")
        return False
    
    # Test schemas
    if not test_schemas():
        print("\n❌ Schema tests failed")
        return False
    
    print("\n✅ All basic tests passed!")
    print("\nNext steps:")
    print("1. Set your OPENAI_API_KEY environment variable")
    print("2. Run: python test_system.py")
    print("3. Run: python start.py")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 