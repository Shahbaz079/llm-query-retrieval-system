import faiss
import numpy as np
import logging
from typing import List, Dict, Any, Optional
from .embedder import EmbeddingSimilarity, embedding_manager
from .schemas import ClauseMatch

logger = logging.getLogger(__name__)


class VectorRetriever:
    """Handles vector-based document retrieval using FAISS."""
    
    def __init__(self, dimension: int = 1536):  # Updated for sentence-transformers
        self.dimension = dimension
        self.index = None
        self.document_texts = []
        self.document_metadata = []
        self.is_indexed = False
    
    def build_index(self, embeddings: List[List[float]], 
                   texts: List[str], 
                   metadata: List[Dict[str, Any]]) -> None:
        """Build FAISS index from document embeddings."""
        if not embeddings:
            logger.warning("No embeddings provided for indexing")
            return
        
        # Convert to numpy array
        embeddings_array = np.array(embeddings, dtype=np.float32)
        
        # Create FAISS index
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        self.index.add(embeddings_array)
        
        # Store document data
        self.document_texts = texts
        self.document_metadata = metadata
        self.is_indexed = True
        
        logger.info(f"Built FAISS index with {len(embeddings)} documents")
    
    def search(self, query_embedding: List[float], 
               top_k: int = 5, 
               similarity_threshold: float = 0.7) -> List[ClauseMatch]:
        """Search for similar documents using FAISS."""
        if not self.is_indexed or not self.index:
            logger.warning("Index not built, returning empty results")
            return []
        
        # Convert query to numpy array
        query_array = np.array([query_embedding], dtype=np.float32)
        
        # Search using FAISS
        similarities, indices = self.index.search(query_array, top_k)
        
        # Convert to ClauseMatch objects
        results = []
        for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
            if idx < 0 or idx >= len(self.document_texts):
                continue
            
            if similarity >= similarity_threshold:
                metadata = self.document_metadata[idx] if idx < len(self.document_metadata) else {}
                
                results.append(ClauseMatch(
                    text=self.document_texts[idx],
                    similarity_score=float(similarity),
                    page_number=metadata.get('page_number'),
                    section=metadata.get('section')
                ))
        
        return results
    
    def search_multiple_queries(self, query_embeddings: List[List[float]], 
                               top_k: int = 5, 
                               similarity_threshold: float = 0.7) -> List[List[ClauseMatch]]:
        """Search for multiple queries at once."""
        if not self.is_indexed or not self.index:
            return [[] for _ in query_embeddings]
        
        # Convert queries to numpy array
        queries_array = np.array(query_embeddings, dtype=np.float32)
        
        # Search using FAISS
        similarities, indices = self.index.search(queries_array, top_k)
        
        # Convert to results
        all_results = []
        for query_idx in range(len(query_embeddings)):
            query_results = []
            for i, (similarity, idx) in enumerate(zip(similarities[query_idx], indices[query_idx])):
                if idx < 0 or idx >= len(self.document_texts):
                    continue
                
                if similarity >= similarity_threshold:
                    metadata = self.document_metadata[idx] if idx < len(self.document_metadata) else {}
                    
                    query_results.append(ClauseMatch(
                        text=self.document_texts[idx],
                        similarity_score=float(similarity),
                        page_number=metadata.get('page_number'),
                        section=metadata.get('section')
                    ))
            
            all_results.append(query_results)
        
        return all_results
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the index."""
        if not self.is_indexed:
            return {
                "indexed": False,
                "document_count": 0,
                "dimension": self.dimension
            }
        
        return {
            "indexed": True,
            "document_count": len(self.document_texts),
            "dimension": self.dimension,
            "index_type": "FAISS_IndexFlatIP"
        }


class HybridRetriever:
    """Combines vector and keyword search for better retrieval."""
    
    def __init__(self, vector_retriever: VectorRetriever):
        self.vector_retriever = vector_retriever
    
    def search(self, query: str, 
               query_embedding: List[float],
               top_k: int = 5,
               similarity_threshold: float = 0.7) -> List[ClauseMatch]:
        """Perform hybrid search combining vector and keyword search."""
        # Vector search
        vector_results = self.vector_retriever.search(
            query_embedding, top_k, similarity_threshold
        )
        
        # Keyword search
        keyword_results = self._keyword_search(query, top_k)
        
        # Combine results
        combined_results = self._combine_results(vector_results, keyword_results, top_k)
        
        return combined_results
    
    def _keyword_search(self, query: str, top_k: int) -> List[ClauseMatch]:
        """Simple keyword-based search."""
        if not self.vector_retriever.document_texts:
            return []
        
        query_words = set(query.lower().split())
        results = []
        
        for i, text in enumerate(self.vector_retriever.document_texts):
            text_words = set(text.lower().split())
            overlap = len(query_words.intersection(text_words))
            
            if overlap > 0:
                similarity = overlap / len(query_words)
                metadata = self.vector_retriever.document_metadata[i] if i < len(self.vector_retriever.document_metadata) else {}
                
                results.append(ClauseMatch(
                    text=text,
                    similarity_score=similarity,
                    page_number=metadata.get('page_number'),
                    section=metadata.get('section')
                ))
        
        # Sort by similarity and return top_k
        results.sort(key=lambda x: x.similarity_score, reverse=True)
        return results[:top_k]
    
    def _combine_results(self, vector_results: List[ClauseMatch], 
                        keyword_results: List[ClauseMatch], 
                        top_k: int) -> List[ClauseMatch]:
        """Combine vector and keyword search results."""
        # Create a combined list with deduplication
        seen_texts = set()
        combined = []
        
        # Add vector results first (higher priority)
        for result in vector_results:
            if result.text not in seen_texts:
                combined.append(result)
                seen_texts.add(result.text)
        
        # Add keyword results
        for result in keyword_results:
            if result.text not in seen_texts:
                combined.append(result)
                seen_texts.add(result.text)
        
        # Sort by similarity score and return top_k
        combined.sort(key=lambda x: x.similarity_score, reverse=True)
        return combined[:top_k]


class ClauseRetriever:
    """High-level clause retrieval interface."""
    
    def __init__(self, vector_retriever: VectorRetriever):
        self.vector_retriever = vector_retriever
        self.hybrid_retriever = HybridRetriever(vector_retriever)
    
    async def retrieve_clauses(self, 
                              query: str,
                              query_embedding: List[float],
                              top_k: int = 5,
                              similarity_threshold: float = 0.7) -> List[ClauseMatch]:
        """Retrieve relevant clauses for a query."""
        try:
            # Use hybrid search for better results
            results = self.hybrid_retriever.search(
                query, query_embedding, top_k, similarity_threshold
            )
            
            logger.info(f"Retrieved {len(results)} clauses for query: {query[:50]}...")
            return results
            
        except Exception as e:
            logger.error(f"Failed to retrieve clauses: {e}")
            return []
    
    async def retrieve_clauses_for_multiple_queries(self,
                                                   queries: List[str],
                                                   query_embeddings: List[List[float]],
                                                   top_k: int = 5,
                                                   similarity_threshold: float = 0.7) -> List[List[ClauseMatch]]:
        """Retrieve clauses for multiple queries."""
        results = []
        
        for query, embedding in zip(queries, query_embeddings):
            clauses = await self.retrieve_clauses(query, embedding, top_k, similarity_threshold)
            results.append(clauses)
        
        return results
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        return self.vector_retriever.get_index_stats() 