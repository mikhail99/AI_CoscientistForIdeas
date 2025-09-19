# Semantic Enhanced AI Co-scientist Framework

This module extends the base AI Co-scientist framework with semantic search capabilities, allowing the system to retrieve and utilize relevant research papers during the hypothesis generation, review, and evolution processes.

## Overview

The `SemanticEnhancedAIScientistFramework` class inherits from the base `AIScientistFramework` and adds semantic search functionality using ChromaDB. This enhancement allows the AI agents to access current scientific literature and knowledge in the domain, resulting in more informed and relevant hypothesis generation and evaluation.

## Features

- **Semantic Paper Retrieval**: Uses ChromaRetriever to fetch relevant research papers based on queries
- **Enhanced Agent Prompts**: Modified prompts for all agents to include relevant paper information
- **Context Injection**: Automatically injects relevant papers into agent prompts during workflow execution
- **Improved Decision Making**: Agents make better decisions informed by current scientific literature

## Architecture

```mermaid
graph TD
    A[Semantic Enhanced AI Co-scientist] --> B[ChromaRetriever]
    A --> C[Hypothesis Generation Agent]
    A --> D[Hypothesis Reflection Agent]
    A --> E[Hypothesis Evolution Agent]
    A --> F[Meta-Review Agent]
    
    B --> G[ChromaDB]
    G --> H[Paper Embeddings]
    
    C --> I[Semantic Context]
    D --> I
    E --> I
    F --> I
    
    I --> J[Enhanced Decision Making]
```

## Usage

```python
from ai_coscientist.semantic_enhanced_framework import SemanticEnhancedAIScientistFramework

# Initialize the framework
scientist = SemanticEnhancedAIScientistFramework(
    model_name="gpt-4.1",
    max_iterations=3,
    verbose=True
)

# Define a research goal
research_goal = "Develop novel approaches for improving computer vision models' robustness to adversarial attacks"

# Run the research workflow
results = scientist.run_research_workflow(research_goal)

# Access the results
top_hypotheses = results["top_ranked_hypotheses"]
meta_insights = results["meta_review_insights"]
```

## Key Components

### SemanticEnhancedAIScientistFramework

The main class that extends the base framework with semantic search capabilities.

#### Methods

- `_get_relevant_papers(query: str) -> str`: Retrieves relevant papers based on a query
- `_inject_papers_into_prompt(prompt: str, query: str) -> str`: Injects relevant papers into an agent prompt
- Enhanced versions of all agent prompt methods with semantic context
- Enhanced workflow methods that inject semantic context at key points

### Workflow Integration

The semantic search is integrated at key points in the research workflow:

1. **Generation Phase**: Relevant papers are retrieved based on the research goal and injected into the generation agent prompt
2. **Reflection Phase**: Relevant papers are retrieved for each hypothesis and injected into the reflection agent prompt
3. **Evolution Phase**: Relevant papers are retrieved for each hypothesis and injected into the evolution agent prompt
4. **Meta-Review Phase**: Relevant papers are retrieved based on all hypotheses and injected into the meta-review agent prompt

## Data Models

### Paper Retrieval Result

The ChromaRetriever returns papers in the following format:
```
Paper 1:
Title: Attention Is All You Need
Authors: Vaswani et al.
Published: 2017-06-12
Summary: We propose a new simple network architecture called Transformer based solely on attention mechanisms...

Paper 2:
Title: ...
```

## Testing

Run the unit tests to verify the implementation:

```bash
python -m pytest tests/test_semantic_enhanced_framework.py -v
```

## Example

See `semantic_example.py` for a complete example of how to use the semantic enhanced framework.