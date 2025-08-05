import json
import logging
from typing import List, Dict, Any, Optional
import os
from dotenv import load_dotenv
from .groq_client import groq_client
from .schemas import (
    DocumentInput
)

load_dotenv()

logger = logging.getLogger(__name__)


class QueryParser:
    """Parses natural language queries and extracts structured information."""
    
    def __init__(self, api_key: Optional[str] = None):
        # API key is not needed for Groq, handled in groq_client
        pass
    
    async def parse_query(self, query: str, model: str = None) -> Dict[str, Any]:
        """Parse natural language query into structured format using Groq."""
        try:
            logger.info("parsing query")
            system_prompt = """You are an expert query parser for document analysis. \
Parse the user's question and extract structured information.\n\nReturn a JSON object with the following structure:\n{\n    \"intent\": \"coverage_check|condition_check|requirement_check|general_inquiry\",\n    \"primary_entity\": \"the main subject being asked about\",\n    \"conditions\": [\"list of specific conditions mentioned\"],\n    \"timeframe\": \"any time-related requirements\",\n    \"output_format\": \"boolean|detailed|list\",\n    \"confidence\": 0.95\n}\n\nExamples:\n- \"Does this policy cover knee surgery?\" → {\"intent\": \"coverage_check\", \"primary_entity\": \"knee surgery\", \"conditions\": [], \"output_format\": \"boolean\"}\n- \"What are the waiting periods for maternity benefits?\" → {\"intent\": \"requirement_check\", \"primary_entity\": \"maternity benefits\", \"conditions\": [\"waiting periods\"], \"output_format\": \"detailed\"}\n"""
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Parse this query: {query}"}
            ]
            response = groq_client.chat_completion(messages, temperature=0.1, max_tokens=500)
            try:
                parsed = json.loads(response)
                return parsed
            except json.JSONDecodeError:
                return self._fallback_parse(query)
        except Exception as e:
            logger.error(f"Failed to parse query: {e}")
            return self._fallback_parse(query)
    
    def _fallback_parse(self, query: str) -> Dict[str, Any]:
        """Fallback parsing when LLM parsing fails."""
        query_lower = query.lower()
        
        # Simple keyword-based parsing
        intent = "general_inquiry"
        if any(word in query_lower for word in ["cover", "coverage", "covered"]):
            intent = "coverage_check"
        elif any(word in query_lower for word in ["condition", "requirement", "waiting"]):
            intent = "requirement_check"
        elif any(word in query_lower for word in ["condition", "term"]):
            intent = "condition_check"
        
        return {
            "intent": intent,
            "primary_entity": query,
            "conditions": [],
            "timeframe": None,
            "output_format": "detailed",
            "confidence": 0.7
        }


class DocumentPreprocessor:
    """Preprocesses documents for optimal embedding and retrieval."""
    
    def __init__(self):
        self.processed_chunks = []
    
    async def preprocess_documents(self, documents: List[DocumentInput]) -> List[Dict[str, Any]]:
        """Preprocess all documents and create searchable chunks."""
        all_chunks = []

        for doc in documents:
            try:
                chunks =await self._process_single_document(doc)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"Failed to preprocess document: {e}")
                continue

        self.processed_chunks = all_chunks
        return all_chunks

    async def _process_single_document(self, document: DocumentInput) -> List[Dict[str, Any]]:
        """Process a single DocumentInput into searchable chunks."""
        from .utils import document_processor, text_chunker

        chunks = []

        # Extract content
        if document.url:
            
            content = await document_processor.fetch_blob_content(document.url)
        elif document.content:
            content = document.content.encode("utf-8")
        else:
            raise ValueError("Document must have either 'url' or 'content'.")

        # Extract file_type
        file_type = document.file_type.value if hasattr(document.file_type, "value") else document.file_type
        metadata = document.metadata or {}
        logger.info(f"blob content:{content}")
        logger.info(f"file-Type:{file_type}")
        # Extract text from the content
        extracted = document_processor.extract_text(content, file_type, metadata)

        logger.info(f"extracted-Text: {str(extracted)[:300]}...")

        for chunk_data in extracted["chunks"]:
            text_chunks = text_chunker.chunk_text(chunk_data["text"], {
                "page_number": chunk_data.get("page_number"),
                "section": chunk_data.get("section"),
                "file_type": file_type,
                **metadata,
            })

            for chunk in text_chunks:
                chunks.append({
                    "text": chunk["text"],
                    "metadata": {
                        **chunk["metadata"],
                        "original_chunk": chunk_data,
                        "document_id": metadata.get("document_id", "unknown"),
                    },
                })

        return chunks
    
    def get_chunks_for_embedding(self) -> List[str]:
        """Get list of text chunks for embedding."""
        return [chunk['text'] for chunk in self.processed_chunks]
    
    def get_chunk_metadata(self) -> List[Dict[str, Any]]:
        """Get metadata for all chunks."""
        return [chunk['metadata'] for chunk in self.processed_chunks]


class QueryEnhancer:
    """Enhances queries for better retrieval."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if self.api_key:
            self.client = groq_client # Changed from OpenAI to groq_client
        else:
            self.client = None
    
    async def enhance_query(self, query: str, context: List[str] = None) -> str:
        """Enhance query with context and synonyms."""
        if not self.client:
            return query
        
        try:
            context_text = ""
            if context:
                context_text = f"\nContext from documents: {' '.join(context[:3])}"
            
            system_prompt = """You are an expert at enhancing queries for document retrieval.
            Enhance the user's query to be more specific and include relevant synonyms and terms
            that might appear in legal, insurance, or compliance documents.
            
            Return only the enhanced query, nothing else."""
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Enhance this query for document retrieval:{context_text}\nQuery: {query}"}
            ]
            response = groq_client.chat_completion(messages, temperature=0.3, max_tokens=200)
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Failed to enhance query: {e}")
            return query
    
    def create_search_queries(self, original_query: str, parsed_query: Dict[str, Any]) -> List[str]:
        """Create multiple search queries for better retrieval."""
        queries = [original_query]
        
        # Add variations based on parsed intent
        if parsed_query.get('intent') == 'coverage_check':
            primary_entity = parsed_query.get('primary_entity', '')
            if primary_entity:
                queries.extend([
                    f"coverage {primary_entity}",
                    f"policy covers {primary_entity}",
                    f"benefits {primary_entity}",
                    f"insurance {primary_entity}"
                ])
        
        elif parsed_query.get('intent') == 'requirement_check':
            primary_entity = parsed_query.get('primary_entity', '')
            if primary_entity:
                queries.extend([
                    f"requirements {primary_entity}",
                    f"conditions {primary_entity}",
                    f"waiting period {primary_entity}",
                    f"eligibility {primary_entity}"
                ])
        
        # Remove duplicates while preserving order
        seen = set()
        unique_queries = []
        for query in queries:
            if query.lower() not in seen:
                seen.add(query.lower())
                unique_queries.append(query)
        
        return unique_queries[:5]  # Limit to 5 queries 