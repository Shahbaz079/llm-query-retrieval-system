import os
import logging
from typing import List, Dict, Any, Optional
import numpy as np
import openai
import requests
from dotenv import load_dotenv

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

logger = logging.getLogger(__name__)


OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_EMBEDDING_DIMENSION = 1536  # For text-embedding-3-small

class EmbeddingManager:
    """Manages text embeddings using OPenAi."""
    
    def __init__(self, model_name: str =OPENAI_EMBEDDING_MODEL ):
        self.model_name = model_name
        
        self.embeddings_cache = {}
        self.dimension = OPENAI_EMBEDDING_DIMENSION
        
    
    async def get_single_embedding(self, text: str) -> List[float]:
        """Get embedding for a single text."""
        if not text or not text.strip():
            return [0.0] * self.dimension
        
        # Check cache first
        cache_key = text.strip()
        if cache_key in self.embeddings_cache:
            return self.embeddings_cache[cache_key]
        
        try:
            logger.info(f"Requesting embedding from OpenAI for single text.")
            response =await openai.embeddings.create(
                model=self.model_name,
                input=text.strip()
            )
            embedding = response.data[0].embedding
            self.embeddings_cache[cache_key] = embedding
            return embedding
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            return [0.0] * self.dimension
    
    async def get_batch_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts."""
        if not texts:
            return []
        
        # Filter out empty texts
        valid_texts = [text.strip() for text in texts if text and text.strip()]
        if not valid_texts:
            return [[0.0] * self.dimension] * len(texts)
        
        try:
            response = await openai.Embedding.create(
                model=self.model_name,
                input=valid_texts
            )
            embeddings_list = [item.embedding for item in response.data]
            
            # Cache individual embeddings
            for text, embedding in zip(valid_texts, embeddings_list):
                self.embeddings_cache[text] = embedding
            
            # Return embeddings for all texts (including empty ones)
            result = []
            valid_idx = 0
            for text in texts:
                if text and text.strip():
                    result.append(embeddings_list[valid_idx])
                    valid_idx += 1
                else:
                    result.append([0.0] * self.dimension)
            
            return result
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            return [[0.0] * self.dimension] * len(texts)
    
    def clear_cache(self):
        """Clear the embeddings cache."""
        self.embeddings_cache.clear()
        logger.info("Embeddings cache cleared")
    '''   
    @property
    def model(self):
        return self._model
    
    @model.setter
    def model(self, value):
        self._model = value '''

# Create global instance
embedding_manager = EmbeddingManager()

class DocumentEmbedder:
    """Handles document embedding operations."""
    
    def __init__(self, embedding_manager: EmbeddingManager):
        self.embedding_manager = embedding_manager
    
    async def embed_documents(self, document_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Embed document chunks."""
        try:
            texts = [chunk['text'] for chunk in document_chunks]
            metadata = [chunk.get('metadata', {}) for chunk in document_chunks]
            
            logger.info(f"Embedding {len(texts)} document chunks...")
            embeddings =await self.embedding_manager.get_batch_embeddings(texts)
            
            return {
                "embeddings": embeddings,
                "texts": texts,
                "metadata": metadata
            }
        except Exception as e:
            logger.error(f"Failed to embed documents: {e}")
            raise

class QueryEmbedder:
    """Handles query embedding operations."""
    
    def __init__(self, embedding_manager: EmbeddingManager):
        self.embedding_manager = embedding_manager
    
    def embed_queries(self, queries: List[str]) -> List[List[float]]:
        """Embed multiple queries."""
        try:
            logger.info(f"Embedding {len(queries)} queries...")
            return self.embedding_manager.get_batch_embeddings(queries)
        except Exception as e:
            logger.error(f"Failed to embed queries: {e}")
            raise

class EmbeddingSimilarity:
    """Handles embedding similarity calculations."""
    
    @staticmethod
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        try:
            vec1 = np.array(vec1)
            vec2 = np.array(vec2)
            
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return float(dot_product / (norm1 * norm2))
        except Exception as e:
            logger.error(f"Failed to calculate cosine similarity: {e}")
            return 0.0 