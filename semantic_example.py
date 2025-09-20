"""
Example usage of the SemanticEnhancedAIScientistFramework.
"""

import sys
import os

# Add the parent directory to the path to fix import issues
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Try different import approaches
try:
    from ai_coscientist.semantic_enhanced_framework import SemanticEnhancedAIScientistFramework
except ImportError:
    try:
        from semantic_enhanced_framework import SemanticEnhancedAIScientistFramework
    except ImportError:
        # Last resort - direct file import
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "semantic_enhanced_framework", 
            os.path.join(os.path.dirname(__file__), "semantic_enhanced_framework.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        SemanticEnhancedAIScientistFramework = module.SemanticEnhancedAIScientistFramework


def main():
    # Initialize the semantic enhanced AI Co-scientist framework
    # Use local Ollama model with proper provider specification
    scientist = SemanticEnhancedAIScientistFramework(
        model_name="ollama_chat/qwen3:4b",
        max_iterations=2,  # Reduced iterations for example run
        verbose=True,
        hypotheses_per_generation=5,
        tournament_size=4,
        evolution_top_k=3,
    )
    
    # Define a research goal
    research_goal = "Determine the main cause(s) of climate change"
    
    # Run the research workflow
    results = scientist.run_research_workflow(research_goal)
    
    # Print the results
    print("=== TOP RANKED HYPOTHESES ===")
    for i, hypothesis in enumerate(results["top_ranked_hypotheses"]):
        print(f"{i+1}. {hypothesis['text']}")
        print(f"   Score: {hypothesis['score']}")
        print(f"   Elo Rating: {hypothesis['elo_rating']}")
        print()
    
    print("=== META-REVIEW INSIGHTS ===")
    meta_insights = results["meta_review_insights"]
    if "meta_review_summary" in meta_insights:
        print(f"Summary: {meta_insights['meta_review_summary']}")
    
    print(f"\n=== EXECUTION METRICS ===")
    print(f"Total time: {results['total_workflow_time']:.2f} seconds")
    print(f"Hypotheses generated: {results['execution_metrics']['hypothesis_count']}")
    print(f"Reviews completed: {results['execution_metrics']['reviews_count']}")


if __name__ == "__main__":
    main()