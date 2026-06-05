"""JanusAgent: LLM-driven Janus 2D Semiconductor Discovery Agent.

A pure database-driven agent for discovering Janus 2D semiconductor materials.
No GPU required — all properties are pre-computed in databases.

Quick start:
    export DEEPSEEK_API_KEY="your-key"
    python -m janus_agent.main "Find Janus materials for water splitting"

Or programmatically:
    from janus_agent.core import create_agent
    agent = create_agent(model="deepseek-chat")
    result = agent.run("Find piezoelectric Janus materials")
    print(result)
"""

__version__ = "0.1.0"

from janus_agent.core import SimpleJanusAgent, create_agent

__all__ = ["SimpleJanusAgent", "create_agent"]
