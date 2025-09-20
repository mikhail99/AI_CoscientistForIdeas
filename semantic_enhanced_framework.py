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
            papers = self.paper_retriever.forward(query)
            if papers:
                # Combine papers into a literature review format
                literature_review = "Literature Review:\n\n"
                for i, paper in enumerate(papers):
                    literature_review += f"{i+1}. {paper}\n\n"
                return literature_review
            else:
                return "No relevant literature found."
        except Exception as e:
            logger.error(f"Error retrieving literature: {e}")
            return "Error retrieving relevant literature."

    def _inject_literature_into_prompt(self, prompt: str, query: str) -> str:
        """
        Inject relevant literature review into an agent prompt.
        
        Args:
            prompt: Original agent prompt
            query: Query to use for literature retrieval
            
        Returns:
            Prompt with relevant literature review injected
        """
        if "{relevant_literature}" in prompt:
            relevant_literature = self._get_relevant_literature_review(query)
            prompt = prompt.replace("{relevant_literature}", relevant_literature)
        
        return prompt

    def _get_generation_agent_prompt(self) -> str:
        """Enhanced prompt for the Hypothesis Generation Agent with semantic search context."""
        header = """You are a Hypothesis Generation Agent in an AI Co-scientist framework.
Your role is to generate novel and relevant research hypotheses based on a given research goal.
Use the provided relevant literature review to inform your hypothesis generation:
{relevant_literature}

Consider current scientific literature and knowledge in the domain."""
        task = load_task_semantic_enhanced("generation")
        return f"{header}\n\n{task}"

    def _get_reflection_agent_prompt(self) -> str:
        """Enhanced prompt for the Hypothesis Reflection Agent with semantic search context."""
        header = """You are a Hypothesis Reflection Agent, acting as a scientific peer reviewer.
Your task is to review and critique research hypotheses for correctness, novelty, quality, and potential safety/ethical concerns.

Use the provided relevant literature review to inform your review:
{relevant_literature}"""
        task = load_task_semantic_enhanced("reflection")
        return f"{header}\n\n{task}"

    def _get_ranking_agent_prompt(self) -> str:
        """Enhanced prompt for the Hypothesis Ranking Agent with semantic search context."""
        header = """You are a Hypothesis Ranking Agent. Your role is to rank a set of research hypotheses based on their review scores and other relevant criteria.
Use the provided relevant literature review to inform your ranking decisions:
{relevant_literature}"""
        task = load_task_semantic_enhanced("ranking")
        return f"{header}\n\n{task}"

    def _get_evolution_agent_prompt(self) -> str:
        """Enhanced prompt for the Hypothesis Evolution Agent with semantic search context."""
        header = """You are a Hypothesis Evolution Agent. Your task is to refine and improve the top-ranked research hypotheses based on the reviews and meta-review insights.

Use the provided relevant literature review to inform your evolution process:
{relevant_literature}"""
        task = load_task_semantic_enhanced("evolution")
        return f"{header}\n\n{task}"

    def _get_meta_review_agent_prompt(self) -> str:
        """Enhanced prompt for the Meta-Review Agent with semantic search context."""
        header = """You are a Meta-Review Agent. Your role is to synthesize insights from all the reviews of the research hypotheses.

Use the provided relevant literature review to inform your meta-review:
{relevant_literature}"""
        task = load_task_semantic_enhanced("meta_review")
        return f"{header}\n\n{task}"

    def _get_proximity_agent_prompt(self) -> str:
        """Enhanced prompt for the Proximity Agent (Similarity Analysis) with semantic search context."""
        header = """You are a Proximity Agent, focused on analyzing the similarity between research hypotheses.

Your task is to identify hypotheses that are semantically similar or redundant to maintain diversity in the hypothesis pool.
This helps in clustering related hypotheses and de-duplicating similar ones to ensure diversity in the generated set.

Use the provided relevant literature review to inform your analysis:
{relevant_literature}"""
        task = load_task_semantic_enhanced("proximity")
        return f"{header}\n\n{task}"

    def _get_tournament_agent_prompt(self) -> str:
        """Enhanced prompt for the Tournament Agent with semantic search context."""
        header = """You are a Tournament Judge Agent in an AI Co-scientist framework. Your role is to evaluate pairs of research hypotheses and determine which one is superior for addressing the given research goal.

Use the provided relevant literature review to inform your judgment:
{relevant_literature}"""
        task = load_task_semantic_enhanced("tournament")
        return f"{header}\n\n{task}"

    def _get_supervisor_agent_prompt(self) -> str:
        """Enhanced prompt for the Supervisor Agent with semantic search context."""
        header = """You are a Supervisor Agent in an AI Co-scientist framework. Your role is to oversee the entire hypothesis generation and refinement workflow, ensuring coordination between specialized agents and optimizing the system's performance.

Use the provided relevant literature review to inform your supervision decisions:
{relevant_literature}"""
        task = load_task_semantic_enhanced("supervisor")
        return f"{header}\n\n{task}"

    def _run_generation_phase(self, research_goal: str) -> List[Hypothesis]:
        """
        Run the enhanced hypothesis generation phase with semantic search.
        
        Args:
            research_goal: The research goal to generate hypotheses for
            
        Returns:
            List of generated hypotheses
        """
        start_time = time.time()
        logger.info(f"Starting enhanced generation phase for goal: {research_goal[:100]}...")
        
        # Get relevant literature for the research goal
        enhanced_prompt = self._inject_literature_into_prompt(
            self._get_generation_agent_prompt(), 
            research_goal
        )
        
        # Update the generation agent with the enhanced prompt
        self.generation_agent.system_prompt = enhanced_prompt
        
        # Continue with the original generation phase implementation
        result = super()._run_generation_phase(research_goal)
        
        self._time_execution("enhanced_generation", start_time)
        return result

    def _run_reflection_phase(self, hypotheses: List[Hypothesis]) -> List[Hypothesis]:
        """
        Run the enhanced hypothesis reflection phase with semantic search.
        
        Args:
            hypotheses: List of hypotheses to review
            
        Returns:
            List of reviewed hypotheses
        """
        start_time = time.time()
        logger.info(f"Starting enhanced reflection phase for {len(hypotheses)} hypotheses")
        
        # Update each hypothesis with relevant literature before review
        enhanced_hypotheses = []
        for hypothesis in hypotheses:
            # Get relevant literature for each hypothesis
            enhanced_prompt = self._inject_literature_into_prompt(
                self._get_reflection_agent_prompt(), 
                hypothesis.text
            )
            
            # Update the reflection agent with the enhanced prompt
            self.reflection_agent.system_prompt = enhanced_prompt
            
            # Process this hypothesis
            enhanced_hypotheses.append(hypothesis)
        
        # Continue with the original reflection phase implementation
        result = super()._run_reflection_phase(enhanced_hypotheses)
        
        self._time_execution("enhanced_reflection", start_time)
        return result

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
        
        # Update each hypothesis with relevant literature before evolution
        enhanced_hypotheses = []
        for hypothesis in top_hypotheses:
            # Get relevant literature for each hypothesis
            enhanced_prompt = self._inject_literature_into_prompt(
                self._get_evolution_agent_prompt(), 
                hypothesis.text
            )
            
            # Update the evolution agent with the enhanced prompt
            self.evolution_agent.system_prompt = enhanced_prompt
            
            # Process this hypothesis
            enhanced_hypotheses.append(hypothesis)
        
        # Continue with the original evolution phase implementation
        result = super()._run_evolution_phase(enhanced_hypotheses, meta_review_data)
        
        self._time_execution("enhanced_evolution", start_time)
        return result

    def _run_meta_review_phase(self, reviewed_hypotheses: List[Hypothesis]) -> Dict[str, Any]:
        """
        Run the enhanced meta-review phase with semantic search.
        
        Args:
            reviewed_hypotheses: List of hypotheses with reviews
            
        Returns:
            Meta-review insights and recommendations
        """
        start_time = time.time()
        logger.info(f"Starting enhanced meta-review phase for {len(reviewed_hypotheses)} hypotheses")
        
        # Create a combined query from all hypothesis texts for meta-review
        combined_query = " ".join([h.text for h in reviewed_hypotheses[:5]])  # Limit to first 5 for performance
        
        # Get relevant literature for the meta-review
        enhanced_prompt = self._inject_literature_into_prompt(
            self._get_meta_review_agent_prompt(), 
            combined_query
        )
        
        # Update the meta-review agent with the enhanced prompt
        self.meta_review_agent.system_prompt = enhanced_prompt
        
        # Continue with the original meta-review phase implementation
        result = super()._run_meta_review_phase(reviewed_hypotheses)
        
        self._time_execution("enhanced_meta_review", start_time)
        return result