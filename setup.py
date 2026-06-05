"""JanusAgent: LLM-driven Janus 2D Semiconductor Discovery Agent"""
from setuptools import setup, find_packages

setup(
    name="janus-agent",
    version="0.1.0",
    description="LLM-driven autonomous Janus 2D semiconductor materials discovery agent",
    author="JanusAgent Team",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "langchain>=0.1.0,<0.3.0",
        "langchain-openai>=0.1.0",
        "langchain-community>=0.1.0",
        "pandas>=2.0.0",
        "openpyxl>=3.1.0",
        "chromadb>=0.4.0",
        "sentence-transformers>=2.2.0",
        "streamlit>=1.28.0",
        "pyyaml>=6.0",
        "tiktoken>=0.5.0",
        "python-dotenv>=1.0.0",
        "rich>=13.0.0",
    ],
    entry_points={
        "console_scripts": [
            "janus-agent=janus_agent.cli.main:main",
        ],
    },
)
