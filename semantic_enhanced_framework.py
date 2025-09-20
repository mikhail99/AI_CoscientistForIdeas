"""
SemanticEnhancedAIScientistFramework: Extension of the AI Co-scientist framework with semantic search capabilities.
"""

import json
import time
from typing import Any, Dict, List, Optional
from loguru import logger

# Import the base framework
from .main import AIScientistFramework, Hypothesis
from .utils.prompt_loader import load_task_semantic_enhanced

# Import for semantic search
# from .utils.chroma_retriever import ChromaRetriever


class MockPaperRetriever:
    """Mock paper retriever that returns a placeholder literature review."""
    def forward(self, query: str) -> str:
        logger.info(f"Mock paper retriever received query: {query}")
        return f"(No literature for query: {query})"


class SemanticEnhancedAIScientistFramework(AIScientistFramework):
    """
    Extended AI Co-scientist framework with semantic search capabilities.
    This class inherits from the base AIScientistFramework and adds semantic search functionality
    to enhance the hypothesis generation, review, and evolution processes.
    """

    def __init__(
        self,
        model_name: str = "ollama/qwen3:4b",
        max_iterations: int = 3,
        base_path: Optional[str] = None,
        verbose: bool = False,
        tournament_size: int = 8,
        hypotheses_per_generation: int = 10,
        evolution_top_k: int = 3,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize the SemanticEnhancedAIScientistFramework system with configuration parameters.
        
        Args:
            model_name: Name of the LLM model to use for agents.
            max_iterations: Maximum number of iterations for the research workflow.
            base_path: Base path for saving agent states.
            verbose: Enable verbose logging.
            tournament_size: Number of hypotheses to include in each tournament round.
            hypotheses_per_generation: Number of hypotheses to generate initially.
            evolution_top_k: Number of top hypotheses to evolve in each iteration.
            seed: Random seed for reproducible runs. If None, runs will be non-deterministic.
        """
        # Initialize the parent class
        super().__init__(
            model_name=model_name,
            max_iterations=max_iterations,
            base_path=base_path,
            verbose=verbose,
            tournament_size=tournament_size,
            hypotheses_per_generation=hypotheses_per_generation,
            evolution_top_k=evolution_top_k,
            seed=seed,
        )
        
        # Initialize paper retriever for semantic search
        # self.paper_retriever = ChromaRetriever(collection_name="HFDaily", k=3)
        self.paper_retriever = MockPaperRetriever()
        
        logger.info("SemanticEnhancedAIScientistFramework initialized with semantic search capabilities")

    def _get_relevant_literature_review(self, query: str) -> str:
        """
        Retrieve relevant literature review based on a query.
        
        Args:
            query: Query string to search for relevant literature
            
        Returns:
            Formatted literature review
        """
        try:
            return self.paper_retriever.forward(query)
        except Exception as e:
            logger.error(f"Error retrieving literature: {e}")
            return "Error retrieving relevant literature."

    def _inject_literature_into_prompt(self, prompt: str, queries: List[str]) -> str:
        """
        Inject relevant literature review into an agent prompt.
        
        Args:
            prompt: Original agent prompt
            queries: List of queries to use for literature retrieval
            
        Returns:
            Prompt with relevant literature review injected
        """
        if "{relevant_literature}" in prompt:
            literature_parts = []
            for query in queries:
                literature = self._get_relevant_literature_review(query)
                # Prepend the query itself to the literature
                literature_parts.append(f"Query: {query}\n{literature}")
            
            # Concatenate all literature parts
            combined_literature = "\n\n".join(literature_parts) if literature_parts else "No relevant literature found."
            prompt = prompt.replace("{relevant_literature}", combined_literature)
        
        return prompt

    def _get_evolution_agent_prompt(self) -> str:
        """Enhanced prompt for the Hypothesis Evolution Agent with semantic search context."""
        header = """You are a Hypothesis Evolution Agent. Your task is to refine and improve the top-ranked research hypotheses based on the reviews and meta-review insights.

Use the provided relevant literature review to inform your evolution process:
{relevant_literature}"""
        task = load_task_semantic_enhanced("evolution")
        return f"{header}\n\n{task}"

    def _run_evolution_phase(self, top_hypotheses: List[Hypothesis], meta_review_data: Dict[str, Any]) -> List[Hypothesis]:
        """
        Run the enhanced hypothesis evolution phase with semantic search.
        
        Args:
            top_hypotheses: List of top hypotheses to evolve
            meta_review_data: Meta-review insights for evolution guidance
            
        Returns:
            List of evolved hypotheses
        """
        start_time = time.time()
        logger.info(f"Starting enhanced evolution phase for {len(top_hypotheses)} hypotheses")
        
        # Collect all queries for literature search
        queries = [hypothesis.text for hypothesis in top_hypotheses]
        
        # Get enhanced prompt with literature for all hypotheses
        enhanced_prompt = self._inject_literature_into_prompt(
            self._get_evolution_agent_prompt(), 
            queries
        )
        
        # Update the evolution agent with the enhanced prompt once
        self.evolution_agent.system_prompt = enhanced_prompt
        
        # Continue with the original evolution phase implementation
        result = super()._run_evolution_phase(top_hypotheses, meta_review_data)
        
        self._time_execution("enhanced_evolution", start_time)
        return result