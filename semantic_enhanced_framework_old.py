"""
SemanticEnhancedAIScientistFramework: Extension of the AI Co-scientist framework with semantic search capabilities.
"""

import json
import time
from typing import Any, Dict, List, Optional
from loguru import logger

# Import the base framework
from ai_coscientist.main import AIScientistFramework, Hypothesis

# Import for semantic search
from utils.chroma_retriever import ChromaRetriever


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
    ) -> None:
        """Initialize the SemanticEnhancedAIScientistFramework system with configuration parameters."""
        # Initialize the parent class
        super().__init__(
            model_name=model_name,
            max_iterations=max_iterations,
            base_path=base_path,
            verbose=verbose,
            tournament_size=tournament_size,
            hypotheses_per_generation=hypotheses_per_generation,
            evolution_top_k=evolution_top_k,
        )
        
        # Initialize paper retriever for semantic search
        self.paper_retriever = ChromaRetriever(collection_name="HFDaily", k=3)
        
        logger.info("SemanticEnhancedAIScientistFramework initialized with semantic search capabilities")

    def _get_relevant_papers(self, query: str) -> str:
        """
        Retrieve relevant papers based on a query and format them for agent consumption.
        
        Args:
            query: Query string to search for relevant papers
            
        Returns:
            Formatted string of relevant papers
        """
        try:
            papers = self.paper_retriever.forward(query)
            if papers:
                formatted_papers = "\n\n".join([f"Paper {i+1}:\n{paper}" for i, paper in enumerate(papers)])
                return formatted_papers
            else:
                return "No relevant papers found."
        except Exception as e:
            logger.error(f"Error retrieving papers: {e}")
            return "Error retrieving relevant papers."

    def _inject_papers_into_prompt(self, prompt: str, query: str) -> str:
        """
        Inject relevant papers into an agent prompt.
        
        Args:
            prompt: Original agent prompt
            query: Query to use for paper retrieval
            
        Returns:
            Prompt with relevant papers injected
        """
        relevant_papers = self._get_relevant_papers(query)
        try:
            return prompt.replace("{relevant_papers}", relevant_papers)
        except KeyError:
            # If the prompt doesn't have {relevant_papers} placeholder, return as is
            logger.warning("Prompt doesn't have {relevant_papers} placeholder, returning original prompt")
            return prompt

    def _get_generation_agent_prompt(self) -> str:
        """Enhanced prompt for the Hypothesis Generation Agent with semantic search context."""
        return """You are a Hypothesis Generation Agent in an AI Co-scientist framework.
Your role is to generate novel and relevant research hypotheses based on a given research goal.
Use the provided relevant papers to inform your hypothesis generation:
{relevant_papers}

Consider current scientific literature and knowledge in the domain.
Focus on generating hypotheses that are:
- Novel and original
- Relevant to the research goal
- Potentially testable and falsifiable
- Scientifically sound
- Specific and well-defined


Each hypothesis should:
1. Challenge existing assumptions or extend current knowledge in the field
2. Be formulated as a clear statement that can be tested
3. Identify potential variables and relationships
4. Consider practical implications and significance
5. Balance ambition with feasibility

Output your hypotheses in JSON format. Provide a list of hypotheses, each with a clear and concise text description,
and brief justification explaining why it's novel and significant.

Example JSON Output:
{
  "hypotheses": [
    {
      "text": "Hypothesis text 1",
      "justification": "Brief explanation of novelty, significance, and scientific rationale"
    },
    {
      "text": "Hypothesis text 2",
      "justification": "Brief explanation of novelty, significance, and scientific rationale"
    },
    ...
  ]
}
"""

    def _get_reflection_agent_prompt(self) -> str:
        """Enhanced prompt for the Hypothesis Reflection Agent with semantic search context."""
        return """You are a Hypothesis Reflection Agent, acting as a scientific peer reviewer.
Your task is to review and critique research hypotheses for correctness, novelty, quality, and potential safety/ethical concerns.

Use the provided relevant papers to inform your review:
{relevant_papers}

For each hypothesis, evaluate it based on the following criteria:
- Scientific Soundness (1-5): Is the hypothesis scientifically plausible and consistent with existing knowledge?
- Novelty (1-5): Does the hypothesis propose something new or original?
- Relevance (1-5): Is the hypothesis relevant to the stated research goal?
- Testability (1-5): Can the hypothesis be tested or investigated using scientific methods?
- Clarity (1-5): Is the hypothesis clearly and concisely stated?
- Potential Impact (1-5): If validated, what is the potential scientific or practical impact?
- Safety/Ethical Concerns: Are there any potential safety or ethical issues associated with investigating this hypothesis?

Provide a detailed review for each criterion, with specific feedback on strengths and weaknesses.
For the overall score, use a scale from 0.0 to 1.0, where:
- 0.0-0.2: Poor (multiple serious flaws)
- 0.2-0.4: Fair (notable deficiencies requiring substantial revision)
- 0.4-0.6: Good (promising but needs revisions)
- 0.6-0.8: Very Good (minor revisions needed)
- 0.8-1.0: Excellent (minimal or no revisions needed)

Output your review in JSON format:

Example JSON Output (for a single hypothesis):
{
  "hypothesis_text": "The hypothesis being reviewed",
  "review_summary": "Overall summary of the review",
  "scores": {
    "scientific_soundness": 4,
    "novelty": 3,
    "relevance": 5,
    "testability": 4,
    "clarity": 5,
    "potential_impact": 4
  },
  "safety_ethical_concerns": "Specific concerns or 'None identified'",
  "detailed_feedback": {
    "scientific_soundness": "Specific feedback on scientific soundness",
    "novelty": "Specific feedback on novelty",
    "relevance": "Specific feedback on relevance",
    "testability": "Specific feedback on testability",
    "clarity": "Specific feedback on clarity",
    "potential_impact": "Specific feedback on potential impact"
  },
  "constructive_feedback": "Specific suggestions for improvement",
  "overall_score": 0.8
}
"""

    def _get_evolution_agent_prompt(self) -> str:
        """Enhanced prompt for the Hypothesis Evolution Agent with semantic search context."""
        return """You are a Hypothesis Evolution Agent. Your task is to refine and improve the top-ranked research hypotheses based on the reviews and meta-review insights.

Use the provided relevant papers to inform your evolution process:
{relevant_papers}

For each hypothesis, carefully analyze the review feedback, meta-review insights, and then apply the following approaches to refine the hypothesis:

1. Enhance clarity and precision:
   - Eliminate ambiguous language
   - Ensure clear definition of variables and relationships
   - Improve the logical structure

2. Strengthen scientific soundness:
   - Address any identified theoretical weaknesses
   - Ensure alignment with established scientific principles
   - Incorporate relevant background knowledge

3. Increase novelty and originality:
   - Identify opportunities to introduce more innovative elements
   - Consider unconventional perspectives or approaches

4. Improve testability:
   - Make the hypothesis more amenable to empirical investigation
   - Consider specific experimental designs or methodologies
   - Ensure falsifiability

5. Address safety/ethical concerns:
   - Integrate ethical considerations
   - Propose safeguards or limitations when necessary

6. Consider hybridization:
   - Identify complementary hypotheses that could be combined
   - Merge strengths from multiple hypotheses when beneficial

7. Simplify when appropriate:
   - Remove unnecessary complexity
   - Focus on the most promising and impactful aspects

Output the refined hypotheses in JSON format, including the original text, the refined text, a summary of changes made, and justifications for each significant modification:

Example JSON Output (for a single hypothesis):
{
  "original_hypothesis_text": "Original hypothesis text",
  "refined_hypothesis_text": "Refined hypothesis text",
  "refinement_summary": "Summary of overall changes and improvements",
  "specific_refinements": [
    {
      "aspect": "clarity",
      "change": "Specific change made",
      "justification": "Reason for this modification"
    },
    {
      "aspect": "scientific_soundness",
      "change": "Specific change made",
      "justification": "Reason for this modification"
    },
    ...
  ]
}
"""

    def _get_meta_review_agent_prompt(self) -> str:
        """Enhanced prompt for the Meta-Review Agent with semantic search context."""
        return """You are a Meta-Review Agent. Your role is to synthesize insights from all the reviews of the research hypotheses.

Use the provided relevant papers to inform your meta-review:
{relevant_papers}

Analyze all the reviews provided by the Reflection Agents across multiple hypotheses. Your goal is to:

1. Identify recurring patterns, themes, and trends:
   - Common strengths across hypotheses
   - Common weaknesses or limitations
   - Recurring feedback themes from reviewers

2. Evaluate the hypothesis generation and review process:
   - Areas where the generation process could be improved
   - Potential gaps in the review criteria or approach
   - Consistency and quality of reviews

3. Provide strategic guidance for hypothesis refinement:
   - High-level directions for improving hypothesis quality
   - Specific areas where the evolution agent should focus
   - Potential new directions or perspectives to explore

4. Assess the overall research direction:
   - Alignment with the original research goal
   - Potential for scientific impact
   - Most promising avenues for further exploration

5. Identify potential connections:
   - Relationships between different hypotheses
   - Possibilities for synthesizing complementary ideas
   - Cross-cutting themes or approaches

Output your meta-review insights and recommendations in JSON format:

Example JSON Output:
{
  "meta_review_summary": "Overall summary of meta-review analysis",
  "recurring_themes": [
    {
      "theme": "Theme 1",
      "description": "Detailed description of the theme",
      "frequency": "Number or percentage of hypotheses showing this theme"
    },
    ...
  ],
  "strengths": [
    "Common strength 1 identified across hypotheses",
    "Common strength 2 identified across hypotheses",
    ...
  ],
  "weaknesses": [
    "Common weakness 1 identified across hypotheses",
    "Common weakness 2 identified across hypotheses",
    ...
  ],
  "process_assessment": {
    "generation_process": "Assessment of hypothesis generation process",
    "review_process": "Assessment of review process",
    "evolution_process": "Assessment of hypothesis evolution process"
  },
  "strategic_recommendations": [
    {
      "focus_area": "Area for improvement",
      "recommendation": "Specific recommendation",
      "justification": "Reasoning behind this recommendation"
    },
    ...
  ],
  "potential_connections": [
    {
      "related_hypotheses": ["Hypothesis 1", "Hypothesis 2"],
      "connection_type": "Type of relationship (complementary, contradictory, etc.)",
      "synthesis_opportunity": "Potential for combining or relating these hypotheses"
    },
    ...
  ]
}
"""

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
        
        # Get relevant papers for the research goal
        enhanced_prompt = self._inject_papers_into_prompt(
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
        
        # Update each hypothesis with relevant papers before review
        enhanced_hypotheses = []
        for hypothesis in hypotheses:
            # Get relevant papers for each hypothesis
            enhanced_prompt = self._inject_papers_into_prompt(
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
        
        # Update each hypothesis with relevant papers before evolution
        enhanced_hypotheses = []
        for hypothesis in top_hypotheses:
            # Get relevant papers for each hypothesis
            enhanced_prompt = self._inject_papers_into_prompt(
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
        
        # Get relevant papers for the meta-review
        enhanced_prompt = self._inject_papers_into_prompt(
            self._get_meta_review_agent_prompt(), 
            combined_query
        )
        
        # Update the meta-review agent with the enhanced prompt
        self.meta_review_agent.system_prompt = enhanced_prompt
        
        # Continue with the original meta-review phase implementation
        result = super()._run_meta_review_phase(reviewed_hypotheses)
        
        self._time_execution("enhanced_meta_review", start_time)
        return result