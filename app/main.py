

import logging
import os
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from .routes import router
from .schemas import ErrorResponse

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="HackRx LLM Query System",
    description="A robust LLM-powered retrieval system for document analysis",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "HackRx LLM Query System",
        "version": "1.0.0",
        "description": "A robust LLM-powered retrieval system for document analysis",
        "endpoints": {
            "main": "/api/v1/hackrx/run",
            "health": "/api/v1/health",
            "stats": "/api/v1/stats",
            "test": "/api/v1/test-query",
            "docs": "/docs"
        },
        "supported_document_types": ["pdf", "docx", "email", "txt"],
        "target_domains": ["Insurance", "Legal", "HR", "Compliance"],
        "supported_formats": {
            "original": {
                "description": "Original format with DocumentInput objects",
                "example": {
                    "documents": [{"url": "https://example.com/policy.pdf", "file_type": "pdf"}],
                    "questions": ["What is the grace period?"]
                }
            },
            "webhook": {
                "description": "Organizers' webhook format with direct URLs",
                "example": {
                    "documents": "https://hackrx.blob.core.windows.net/assets/policy.pdf?...",
                    "questions": ["What is the grace period?"]
                }
            }
        }
    }


@app.get("/ping")
async def ping():
    """Simple ping endpoint."""
    return {"message": "pong", "status": "healthy"}


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            details=str(exc),
            error_code="500"
        ).dict()
    )


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all requests."""
    start_time = time.time()
    
    # Log request
    logger.info(f"Request: {request.method} {request.url}")
    
    # Process request
    response = await call_next(request)
    
    # Log response
    process_time = time.time() - start_time
    logger.info(f"Response: {response.status_code} - {process_time:.3f}s")
    
    return response


# Health check for startup
@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    logger.info("Starting HackRx LLM Query System...")
    
    # Check required environment variables
    required_env_vars = ["OPENAI_API_KEY"]
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.warning(f"Missing environment variables: {missing_vars}")
        logger.warning("Some features may not work without proper configuration")
    
    logger.info("HackRx LLM Query System started successfully!")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down HackRx LLM Query System...")


# Import time module for request logging
import time 