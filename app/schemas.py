from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union
from enum import Enum


class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    EMAIL = "email"
    TXT = "txt"


class DocumentInput(BaseModel):
    url: Optional[str] = Field(None, description="Blob URL or file URL")
    content: Optional[str] = Field(None, description="Raw text content")
    file_type: DocumentType = Field(..., description="Type of document")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional metadata")


class QueryRequest(BaseModel):
    documents: List[DocumentInput] = Field(..., description="List of documents to process")
    questions: List[str] = Field(..., description="List of questions to answer")
    model: Optional[str] = Field("gpt-4", description="LLM model to use")
    max_results: Optional[int] = Field(5, description="Maximum number of relevant clauses to retrieve")


# New schema for organizers' webhook format
class WebhookRequest(BaseModel):
    documents: Union[str, List[str]] = Field(..., description="Document URL(s) - can be single URL or list")
    questions: List[str] = Field(..., description="List of questions to answer")
    model: Optional[str] = Field("llama3-8b-8192", description="LLM model to use")
    max_results: Optional[int] = Field(5, description="Maximum number of relevant clauses to retrieve")


class ClauseMatch(BaseModel):
    text: str = Field(..., description="Matched clause text")
    similarity_score: float = Field(..., description="Similarity score")
    page_number: Optional[int] = Field(None, description="Page number if available")
    section: Optional[str] = Field(None, description="Section heading if available")


class QueryAnswer(BaseModel):
    question: str = Field(..., description="Original question")
    answer: str = Field(..., description="Direct answer to the question")
    conditions: Optional[str] = Field(None, description="Specific conditions or requirements")
    supporting_clauses: List[ClauseMatch] = Field(..., description="Supporting clauses from documents")
    reasoning: str = Field(..., description="Explanation of the reasoning")
    confidence: float = Field(..., description="Confidence score (0-1)")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional metadata")


class QueryResponse(BaseModel):
    answers: List[QueryAnswer] = Field(..., description="List of answers to questions")
    processing_time: float = Field(..., description="Total processing time in seconds")
    documents_processed: int = Field(..., description="Number of documents processed")
    model_used: str = Field(..., description="LLM model used for processing")


class HealthResponse(BaseModel):
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    model_status: str = Field(..., description="LLM model status")
    vector_db_status: str = Field(..., description="Vector database status")


class ErrorResponse(BaseModel):
    error: str = Field(..., description="Error message")
    details: Optional[str] = Field(None, description="Additional error details")
    error_code: Optional[str] = Field(None, description="Error code") 