import json
import logging
from typing import List, Dict, Any, Optional
import os
from dotenv import load_dotenv
from .schemas import ClauseMatch, QueryAnswer
from .groq_client import groq_client

load_dotenv()

logger = logging.getLogger(__name__)


class ClauseEvaluator:
    """Evaluates clauses using LLM reasoning."""
    
    def __init__(self, api_key: Optional[str] = None):
        # API key is not needed for Groq, handled in groq_client
        pass
    
    async def evaluate_clauses(self, 
                              query: str,
                              clauses: List[ClauseMatch],
                              parsed_query: Dict[str, Any],
                              model: str = None) -> QueryAnswer:
        """Evaluate clauses and generate structured answer using Groq."""
        if not clauses:
            return QueryAnswer(
                question=query,
                answer="No relevant information found in the documents.",
                conditions=None,
                supporting_clauses=[],
                reasoning="No matching clauses were found for the query.",
                confidence=0.0
            )
        
        try:
            # Prepare context for LLM
            context = self._prepare_context(query, clauses, parsed_query)
            
            # Generate structured response
            system_prompt = """You are an expert document analyst specializing in insurance, legal, and compliance documents.\n\nYour task is to analyze the provided clauses and answer the user's question with a structured response.\n\nReturn a JSON object with the following structure:\n{\n    \"answer\": \"Direct answer to the question (Yes/No/Maybe with explanation)\",\n    \"conditions\": \"Specific conditions, requirements, or limitations mentioned\",\n    \"supporting_clause_indices\": [1, 2], // Indices of clauses that support the answer\n    \"reasoning\": \"Detailed explanation of how the clauses support the answer\",\n    \"confidence\": 0.95, // Confidence score between 0 and 1\n    \"additional_info\": \"Any additional relevant information\"\n}\n"""
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": context}
            ]
            response = groq_client.chat_completion(messages, temperature=0.2, max_tokens=600)
            
            # Parse and validate response
            structured_answer = self._parse_llm_response(response, query, clauses)
            
            return structured_answer
            
        except Exception as e:
            logger.error(f"Failed to evaluate clauses: {e}")
            return self._create_fallback_answer(query, clauses)
    
    def _prepare_context(self, query: str, clauses: List[ClauseMatch], parsed_query: Dict[str, Any]) -> str:
        """Prepare context for LLM evaluation."""
        context_parts = [
            f"Query: {query}",
            f"Query Intent: {parsed_query.get('intent', 'unknown')}",
            f"Primary Entity: {parsed_query.get('primary_entity', 'unknown')}",
            f"Conditions: {', '.join(parsed_query.get('conditions', []))}",
            "\nRelevant Document Clauses:"
        ]
        
        for i, clause in enumerate(clauses, 1):
            context_parts.append(f"\nClause {i} (Similarity: {clause.similarity_score:.3f}):")
            if clause.section:
                context_parts.append(f"Section: {clause.section}")
            if clause.page_number:
                context_parts.append(f"Page: {clause.page_number}")
            context_parts.append(f"Text: {clause.text}")
        
        return "\n".join(context_parts)
    
    def _parse_llm_response(self, response: str, query: str, clauses: List[ClauseMatch]) -> QueryAnswer:
        """Parse LLM response into structured format."""
        try:
            # Try to parse JSON response
            parsed = json.loads(response)
            
            # Extract supporting clauses
            supporting_clauses = []
            if 'supporting_clause_indices' in parsed:
                for idx in parsed['supporting_clause_indices']:
                    if 0 <= idx - 1 < len(clauses):  # Convert to 0-based index
                        supporting_clauses.append(clauses[idx - 1])
            
            return QueryAnswer(
                question=query,
                answer=parsed.get('answer', 'Unable to determine answer'),
                conditions=parsed.get('conditions'),
                supporting_clauses=supporting_clauses,
                reasoning=parsed.get('reasoning', 'No reasoning provided'),
                confidence=parsed.get('confidence', 0.5),
                metadata={
                    'additional_info': parsed.get('additional_info'),
                    'llm_model': 'gpt-4'
                }
            )
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}")
            return self._create_fallback_answer(query, clauses, response)
    
    def _create_fallback_answer(self, query: str, clauses: List[ClauseMatch], raw_response: str = None) -> QueryAnswer:
        """Create fallback answer when LLM parsing fails."""
        if not clauses:
            return QueryAnswer(
                question=query,
                answer="No relevant information found in the documents.",
                conditions=None,
                supporting_clauses=[],
                reasoning="No matching clauses were found for the query.",
                confidence=0.0
            )
        
        # Simple fallback logic
        best_clause = max(clauses, key=lambda x: x.similarity_score)
        
        return QueryAnswer(
            question=query,
            answer=f"Based on the most relevant clause (similarity: {best_clause.similarity_score:.3f}), here is the information found.",
            conditions=None,
            supporting_clauses=[best_clause],
            reasoning=f"Using the clause with highest similarity score ({best_clause.similarity_score:.3f}) as fallback.",
            confidence=min(best_clause.similarity_score, 0.7),
            metadata={
                'fallback': True,
                'raw_response': raw_response
            }
        )


class MultiQueryEvaluator:
    """Evaluates multiple queries efficiently."""
    
    def __init__(self, clause_evaluator: ClauseEvaluator):
        self.clause_evaluator = clause_evaluator
    
    async def evaluate_multiple_queries(self,
                                       queries: List[str],
                                       all_clauses: List[List[ClauseMatch]],
                                       parsed_queries: List[Dict[str, Any]],
                                       model: str = "gpt-4") -> List[QueryAnswer]:
        """Evaluate multiple queries and return structured answers."""
        answers = []
        
        for i, (query, clauses, parsed_query) in enumerate(zip(queries, all_clauses, parsed_queries)):
            try:
                answer = await self.clause_evaluator.evaluate_clauses(
                    query, clauses, parsed_query, model
                )
                answers.append(answer)
                
            except Exception as e:
                logger.error(f"Failed to evaluate query {i}: {e}")
                # Create fallback answer
                answer = QueryAnswer(
                    question=query,
                    answer="Error occurred while processing this query.",
                    conditions=None,
                    supporting_clauses=clauses[:1] if clauses else [],
                    reasoning=f"Processing error: {str(e)}",
                    confidence=0.0,
                    metadata={'error': True}
                )
                answers.append(answer)
        
        return answers


class ConfidenceCalculator:
    """Calculates confidence scores for answers."""
    
    @staticmethod
    def calculate_answer_confidence(clauses: List[ClauseMatch], 
                                  parsed_query: Dict[str, Any],
                                  llm_confidence: float) -> float:
        """Calculate overall confidence score for an answer."""
        if not clauses:
            return 0.0
        
        # Base confidence from LLM
        base_confidence = llm_confidence
        
        # Adjust based on clause quality
        avg_similarity = sum(c.similarity_score for c in clauses) / len(clauses)
        max_similarity = max(c.similarity_score for c in clauses)
        
        # Weight factors
        similarity_weight = 0.4
        coverage_weight = 0.3
        llm_weight = 0.3
        
        # Calculate coverage score (how many clauses support the answer)
        coverage_score = min(len(clauses) / 3.0, 1.0)  # Normalize to 0-1
        
        # Final confidence calculation
        final_confidence = (
            base_confidence * llm_weight +
            avg_similarity * similarity_weight +
            coverage_score * coverage_weight
        )
        
        # Ensure confidence is between 0 and 1
        return max(0.0, min(1.0, final_confidence))
    
    @staticmethod
    def validate_answer_quality(answer: QueryAnswer) -> Dict[str, Any]:
        """Validate the quality of an answer."""
        quality_metrics = {
            'has_answer': bool(answer.answer and answer.answer.strip()),
            'has_reasoning': bool(answer.reasoning and answer.reasoning.strip()),
            'has_supporting_clauses': len(answer.supporting_clauses) > 0,
            'confidence_level': 'high' if answer.confidence >= 0.8 else 'medium' if answer.confidence >= 0.6 else 'low',
            'clause_count': len(answer.supporting_clauses),
            'avg_similarity': sum(c.similarity_score for c in answer.supporting_clauses) / len(answer.supporting_clauses) if answer.supporting_clauses else 0.0
        }
        
        return quality_metrics


# Global evaluator instance
clause_evaluator = ClauseEvaluator() 