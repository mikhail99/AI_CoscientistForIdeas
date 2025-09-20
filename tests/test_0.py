#!/usr/bin/env python3
"""
Test script for creating an agent and calling it multiple times with different prompts.
Each call uses a fresh agent instance to avoid conversation history.
"""

import sys
import os

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swarms import Agent

def _create_fresh_agent(agent_template: Agent) -> Agent:
    """
    Create a fresh agent instance with the same parameters as the template agent.
    
    Args:
        agent_template: The agent to use as a template for creating a fresh agent
        
    Returns:
        A fresh agent instance with the same parameters
    """
    return Agent(
        agent_name=agent_template.agent_name,
        system_prompt=agent_template.system_prompt,
        model_name=agent_template.model_name,
        max_loops=agent_template.max_loops,
        saved_state_path=agent_template.saved_state_path,
        verbose=agent_template.verbose,
    )

def _run_agent_fresh(agent_template: Agent, input_data: str) -> str:
    """
    Create a fresh agent and run it with the given input to ensure no conversation history.
    
    Args:
        agent_template: The agent to use as a template for creating a fresh agent
        input_data: The input data to run the agent with
        
    Returns:
        The response from the agent
    """
    fresh_agent = _create_fresh_agent(agent_template)
    return fresh_agent.run(input_data)

def create_fresh_agent():
    """Create a fresh agent instance with no conversation history."""
    return Agent(
        agent_name="TestAgent",
        system_prompt="You are a helpful assistant that answers questions concisely.",
        model_name="ollama_chat/qwen3:0.6b",
        max_loops=1,
        verbose=True,
    )

def test_agent_with_different_prompts():
    """Create a fresh agent for each call to ensure no conversation history."""
    
    print("=== Test 1: General knowledge question ===")
    try:
        agent1 = create_fresh_agent()
        result1 = _run_agent_fresh(agent1, "What is the capital of France?")
        print(f"Result 1: {result1}")
    except Exception as e:
        print(f"Error in Test 1: {e}")
    
    print("\n=== Test 2: Unrelated question (fresh agent) ===")
    try:
        agent2 = create_fresh_agent()
        result2 = _run_agent_fresh(agent2, "What is the average temperature in Paris during June?")
        print(f"Result 2: {result2}")
    except Exception as e:
        print(f"Error in Test 2: {e}")
    
    print("\n=== Test 3: Another unrelated question (fresh agent) ===")
    try:
        agent3 = create_fresh_agent()
        result3 = _run_agent_fresh(agent3, "Which language is spoken there?")
        print(f"Result 3: {result3}")
    except Exception as e:
        print(f"Error in Test 3: {e}")

    print("\n=== Test 4: Another unrelated question (fresh agent) ===")
    try:
        agent4 = create_fresh_agent()
        result4 = _run_agent_fresh(agent4, "What is the capital of that country?")
        print(f"Result 4: {result4}")
    except Exception as e:
        print(f"Error in Test 4: {e}")

if __name__ == "__main__":
    test_agent_with_different_prompts()