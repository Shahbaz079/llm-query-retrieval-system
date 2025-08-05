import time
import logging
from typing import List, Dict, Any, Union
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from .schemas import (
    QueryRequest, QueryResponse, QueryAnswer, 
    HealthResponse, ErrorResponse, DocumentInput, WebhookRequest, DocumentType
)
from .parser import QueryParser, DocumentPreprocessor, QueryEnhancer
from .embedder import DocumentEmbedder, QueryEmbedder, embedding_manager
from .retriever import VectorRetriever, ClauseRetriever
from .evaluator import ClauseEvaluator, MultiQueryEvaluator
from .utils import DocumentProcessor
import requests
import mimetypes
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Create router
router = APIRouter()

# Global instances
query_parser = QueryParser()
document_preprocessor = DocumentPreprocessor()
query_enhancer = QueryEnhancer()
document_embedder = DocumentEmbedder(embedding_manager)
query_embedder = QueryEmbedder(embedding_manager)
vector_retriever = VectorRetriever()
clause_retriever = ClauseRetriever(vector_retriever)
clause_evaluator = ClauseEvaluator()
multi_query_evaluator = MultiQueryEvaluator(clause_evaluator)
document_processor = DocumentProcessor()


def detect_file_type_from_url(url: str) -> DocumentType:
    """Detect file type from URL or content type."""
    try:
        # Try to get content type from URL
        response = requests.head(url, timeout=10)
        content_type = response.headers.get('content-type', '').lower()
        
        if 'pdf' in content_type or url.lower().endswith('.pdf'):
            return DocumentType.PDF
        elif 'word' in content_type or 'docx' in content_type or url.lower().endswith('.docx'):
            return DocumentType.DOCX
        elif 'email' in content_type or 'msg' in content_type or url.lower().endswith('.msg'):
            return DocumentType.EMAIL
        else:
            return DocumentType.TXT
    except Exception as e:
        logger.warning(f"Could not detect file type from URL {url}: {e}")
        # Default to PDF for blob URLs
        return DocumentType.PDF


def convert_webhook_to_documents(webhook_request: WebhookRequest) -> List[DocumentInput]:
    """Convert webhook request format to internal document format."""
    documents = []
    
    # Handle single URL or list of URLs
    if isinstance(webhook_request.documents, str):
        urls = [webhook_request.documents]
    else:
        urls = webhook_request.documents
    
    for url in urls:
        file_type = detect_file_type_from_url(url)
        documents.append(DocumentInput(
            url=url,
            content=None,
            file_type=file_type,
            metadata={"source": "webhook", "original_url": url}
        ))
    
    return documents


@router.post("/hackrx/run", response_model=QueryResponse)
async def process_query(request: WebhookRequest):
    """Main endpoint for processing queries against documents - handles both formats."""
    try:
        # Determine request type and convert to internal format
      
            # This is the organizers' webhook format
        
        documents = convert_webhook_to_documents(request)
        questions = request.questions
        model =  "llama3-8b-8192"
        max_results = request.max_results or 5
       

        logger.info(documents)
        
        return await _process_query_internal(documents, questions, model, max_results)
        
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Query processing error: {str(e)}"
        )

async def _process_query_internal(
    documents: List[DocumentInput],
    questions: List[str],
    model: str = "llama3-8b-8192",
    max_results: int = 5
) -> QueryResponse:
    """Internal method to process queries with documents."""
    start_time = time.time()

    try:
        # Step 1: Preprocess documents
        try:
            logger.info("Preprocessing documents...")
            document_chunks = await document_preprocessor.preprocess_documents(documents)
            logger.info("Preprocessing complete")

            if not document_chunks:
                raise HTTPException(
                    status_code=400,
                    detail="No valid documents could be pre-processed"
                )
        except Exception as e:
            logger.error(f"Failed to preprocess documents: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Internal server error during document preprocessing: {str(e)}"
            )

        # Step 2: Embed documents
        try:
            logger.info("Embedding documents...")
            embedding_result = await document_embedder.embed_documents(document_chunks)
            logger.info("Embedding complete")
        except Exception as e:
            logger.error(f"Failed to embed documents: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Internal server error during document embedding: {str(e)}"
            )

        # Step 3: Build vector index
        try:
            logger.info("Building vector index...")
            vector_retriever.build_index(
                embedding_result["embeddings"],
                embedding_result["texts"],
                embedding_result["metadata"]
            )
            logger.info("Vector index built successfully")
        except Exception as e:
            logger.error(f"Failed to build vector index: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Internal server error during index building: {str(e)}"
            )

        # Step 4: Process each question
        answers = []

        for question in questions:
            try:
                logger.info(f"Processing question: {question}")

                # Parse query
                try:
                    logger.info("Parsing query...")
                    parsed_query = await query_parser.parse_query(question, model)
                    logger.info("Parsing complete")
                except Exception as e:
                    raise RuntimeError(f"Query parsing failed: {e}")

                # Enhance query
                try:
                    logger.info("Enhancing query...")
                    enhanced_query = await query_enhancer.enhance_query(question)
                    logger.info("Enhancement complete")
                except Exception as e:
                    raise RuntimeError(f"Query enhancement failed: {e}")

                # Create multiple search queries
                try:
                    logger.info("Generating search queries...")
                    search_queries = query_enhancer.create_search_queries(question, parsed_query)
                except Exception as e:
                    raise RuntimeError(f"Search query generation failed: {e}")

                # Embed queries
                try:
                    logger.info("Embedding search queries...")
                    query_embeddings = await query_embedder.embed_queries(search_queries)
                except Exception as e:
                    raise RuntimeError(f"Query embedding failed: {e}")

                # Retrieve relevant clauses
                all_clauses = []
                try:
                    logger.info("Retrieving clauses...")
                    for query, query_embedding in zip(search_queries, query_embeddings):
                        clauses = await clause_retriever.retrieve_clauses(query, query_embedding, max_results)
                        all_clauses.extend(clauses)
                except Exception as e:
                    raise RuntimeError(f"Clause retrieval failed: {e}")

                # Deduplicate and sort clauses
                try:
                    logger.info("Filtering and sorting clauses...")
                    seen_texts = set()
                    unique_clauses = []
                    for clause in all_clauses:
                        if clause.text not in seen_texts:
                            unique_clauses.append(clause)
                            seen_texts.add(clause.text)

                    unique_clauses.sort(key=lambda x: x.similarity_score, reverse=True)
                    top_clauses = unique_clauses[:max_results]
                except Exception as e:
                    raise RuntimeError(f"Clause sorting failed: {e}")

                # Evaluate clauses
                try:
                    logger.info("Evaluating clauses...")
                    answer = await clause_evaluator.evaluate_clauses(
                        question, top_clauses, parsed_query, model
                    )
                    answers.append(answer)
                    logger.info("Evaluation complete")
                except Exception as e:
                    raise RuntimeError(f"Clause evaluation failed: {e}")

            except Exception as e:
                logger.error(f"Failed to process question '{question}': {e}")
                error_answer = QueryAnswer(
                    question=question,
                    answer="Error occurred while processing this question.",
                    conditions=None,
                    supporting_clauses=[],
                    reasoning=f"Processing error: {str(e)}",
                    confidence=0.0,
                    metadata={'error': True, 'error_details': str(e)}
                )
                answers.append(error_answer)

        processing_time = time.time() - start_time
        return QueryResponse(
            answers=answers,
            processing_time=processing_time,
            documents_processed=len(documents),
            model_used=model
        )

    except Exception as e:
        logger.error(f"Failed to process query request: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        # Check OpenAI API
        model_status = "healthy"
        try:
            # Simple test call
            test_response =await embedding_manager.get_single_embedding("test")
            if not test_response or len(test_response) == 0:
                model_status = "unhealthy"
        except Exception as e:
            logger.error(f"OpenAI API check failed: {e}")
            model_status = "unhealthy"
        
        # Check vector database
        vector_db_status = "healthy"
        try:
            stats = clause_retriever.get_index_stats()
            if not stats.get("indexed", False):
                vector_db_status = "no_index"
        except Exception as e:
            logger.error(f"Vector DB check failed: {e}")
            vector_db_status = "unhealthy"
        
        return HealthResponse(
            status="healthy" if model_status == "healthy" and vector_db_status == "healthy" else "degraded",
            version="1.0.0",
            model_status=model_status,
            vector_db_status=vector_db_status
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            version="1.0.0",
            model_status="unknown",
            vector_db_status="unknown"
        )


@router.get("/stats")
async def get_stats():
    """Get system statistics."""
    try:
        index_stats = clause_retriever.get_index_stats()
        
        return {
            "vector_index": index_stats,
            "embedding_cache_size": len(embedding_manager.embeddings_cache),
            "supported_document_types": ["pdf", "docx", "email", "txt"],
            "max_chunk_size": 300,
            "embedding_model": embedding_manager.model
        }
        
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get stats: {str(e)}"
        )


@router.post("/clear-cache")
async def clear_cache():
    """Clear embedding cache."""
    try:
        embedding_manager.clear_cache()
        return {"message": "Cache cleared successfully"}
        
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear cache: {str(e)}"
        )


@router.post("/test-query")
async def test_query():
    
    try:
        # Sample test data
        test_request = QueryRequest(
            documents=[
                DocumentInput(
                    content="This insurance policy covers knee surgery after a 24-month waiting period. All claims must be pre-authorized by the insurance provider.",
                    file_type="txt",
                    metadata={"document_id": "test_policy"}
                )
            ],
            questions=[
                "Does this policy cover knee surgery?",
                "What is the waiting period for knee surgery?"
            ],
            model="llama3-8b-8192",
            max_results=3
        )
        
        # Process the test request
        response = await process_query(test_request)
        
        return {
            "test_results": response,
            "message": "Test completed successfully"
        }
        
    except Exception as e:
        logger.error(f"Test query failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Test failed: {str(e)}"
        )


# Error handlers
#@router.exception_handler(HTTPException)
#async def http_exception_handler(request, exc):
 #   """Handle HTTP exceptions."""
 #   return JSONResponse(
  #      status_code=exc.status_code,
   #     content=ErrorResponse(
   #         error=exc.detail,
    #        error_code=str(exc.status_code)
     #   ).dict()
    #)


#@router.exception_handler(Exception)
#async def general_exception_handler(request, exc):
#    """Handle general exceptions."""
#    logger.error(f"Unhandled exception: {exc}")
#    return JSONResponse(
#        status_code=500,
#        content=ErrorResponse(
#            error="Internal server error",
#            details=str(exc),
#            error_code="500"
#        ).dict()
#    ) }