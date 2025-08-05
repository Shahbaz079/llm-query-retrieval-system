# LLM-Powered Retrieval System

## Features
- Handles long, unstructured documents (PDFs, DOCX, emails)
- Natural language query parsing
- Semantic clause retrieval
- LLM-powered reasoning (now using Groq Llama3-8b-8192)
- Structured, explainable JSON answers
- FastAPI backend
- FAISS for vector search
- OpenAI for embeddings (can be swapped for free alternatives)
- Groq for completions (default)
- **Supports both original and organizers' formats**

## Environment Variables

- `OPENAI_API_KEY`: Your OpenAI API key (for embeddings)
- `GROQ_API_KEY`: Your Groq API key (for completions, default: `llama3-8b-8192`)

## Model Configuration
- **Embeddings:** `text-embedding-3-small` (OpenAI)
- **Completions:** `llama3-8b-8192` (Groq, extremely fast and cheap)

## API Endpoint: `/api/v1/hackrx/run`

The system supports **both formats** in the same endpoint:

### 1. Original Format
```json
{
  "documents": [
    {
      "url": "https://example.com/policy.pdf",
      "file_type": "pdf",
      "metadata": {"document_id": "policy_2024"}
    }
  ],
  "questions": ["Does this policy cover knee surgery?"],
  "model": "llama3-8b-8192",
  "max_results": 5
}
```

### 2. Organizers' Webhook Format
```json
{
  "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf?sv=2023-01-03&st=2025-07-04T09%3A11%3A24Z&se=2027-07-05T09%3A11%3A00Z&sr=b&sp=r&sig=N4a9OU0w0QXO6AOIBiu4bpl7AXvEZogeT%2FjUHNO7HzQ%3D",
  "questions": [
    "What is the grace period for premium payment?",
    "What is the waiting period for pre-existing diseases?"
  ],
  "model": "llama3-8b-8192",
  "max_results": 5
}
```

## How to Use Groq
1. [Sign up for Groq](https://console.groq.com/)
2. Get your API key
3. Set `GROQ_API_KEY` in your `.env` or environment

## Switching LLM Providers
- The system is now configured to use Groq for all completions (query parsing, clause reasoning, etc.)
- You can switch back to OpenAI by editing `app/parser.py` and `app/evaluator.py` to use OpenAI's client

## Quick Start
1. Set your API keys in `.env` or environment
2. `python start.py`
3. Use the `/api/v1/hackrx/run` endpoint

## Testing
```bash
python test_webhook.py
```

## Notes
- Groq is **extremely fast** and **very cheap** (~$0.0001 per 1K tokens)
- OpenAI is still used for embeddings unless you switch to a free alternative
- **Single endpoint handles both formats automatically**
- **Automatic document type detection from URLs**
- **Supports both single URL and list of URLs**

---
For more details, see the full documentation below. 