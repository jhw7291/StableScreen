#!/usr/bin/env python3
"""JanusAgent — LLM-driven Janus 2D Semiconductor Discovery.

Quick start:
    export DEEPSEEK_API_KEY="your-api-key"
    python -m janus_agent.main "Find Janus materials for water splitting"

Or use the CLI:
    pip install -e .
    janus-agent run "Find Janus materials for water splitting"
"""

import os
import sys
import argparse

# Ensure parent directory is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from janus_agent.core import SimpleJanusAgent, create_agent
from janus_agent.config import config


def main():
    parser = argparse.ArgumentParser(
        description="🔬 JanusAgent — LLM-driven Janus 2D Semiconductor Discovery Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic query
  python -m janus_agent.main "Find Janus 2D semiconductors for photocatalytic water splitting"

  # With specific model
  python -m janus_agent.main --model deepseek-chat "Which Janus materials have the highest piezoelectric response?"

  # With higher temperature for more creative answers
  python -m janus_agent.main --temperature 0.3 "Suggest promising Janus materials for CO2 reduction"

  # Show database statistics
  python -m janus_agent.main --stats

  # Setup databases only
  python -m janus_agent.main --setup

  # Launch web interface (requires streamlit)
  python -m janus_agent.main --web
        """,
    )

    parser.add_argument(
        "query", nargs="?", type=str,
        help="Your research question in natural language"
    )
    parser.add_argument(
        "--model", "-m", type=str, default="deepseek-chat",
        help="LLM model name (default: deepseek-chat)"
    )
    parser.add_argument(
        "--temperature", "-t", type=float, default=0.0,
        help="Generation temperature (default: 0.0)"
    )
    parser.add_argument(
        "--api-key", type=str, default=None,
        help="API key (or set DEEPSEEK_API_KEY env var)"
    )
    parser.add_argument(
        "--api-base", type=str, default=None,
        help="API base URL (default: https://api.deepseek.com)"
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="Suppress agent reasoning steps"
    )
    parser.add_argument(
        "--max-steps", type=int, default=10,
        help="Maximum agent reasoning steps (default: 10)"
    )
    parser.add_argument(
        "--setup", action="store_true",
        help="Initialize databases and exit"
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Show database statistics and exit"
    )
    parser.add_argument(
        "--web", action="store_true",
        help="Launch Streamlit web interface"
    )

    args = parser.parse_args()

    # Handle API key
    if args.api_key:
        os.environ["DEEPSEEK_API_KEY"] = args.api_key
        config["api_key"] = args.api_key
    if args.api_base:
        os.environ["DEEPSEEK_API_BASE"] = args.api_base
        config["api_base"] = args.api_base

    # --setup
    if args.setup:
        print("🔧 Initializing JanusAgent databases...")
        from janus_agent.database.seed_data import create_database, create_app_requirements_table
        create_database()
        create_app_requirements_table()
        print("✅ Setup complete! Databases and knowledge tables are ready.")
        return

    # --stats
    if args.stats:
        from janus_agent.database import get_janus_stats, get_table_schema
        print("=" * 60)
        print(" JanusAgent Database Statistics")
        print("=" * 60)
        print()
        print(get_janus_stats())
        print()
        print(get_table_schema("janus_materials"))
        return

    # --web
    if args.web:
        try:
            import subprocess
            app_path = os.path.join(os.path.dirname(__file__), "app.py")
            subprocess.run([sys.executable, "-m", "streamlit", "run", app_path])
        except ImportError:
            print("❌ Streamlit not installed. Install it with: pip install streamlit")
        return

    # --run (default)
    if not args.query:
        parser.print_help()
        return

    # Check API key
    api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("=" * 60)
        print("⚠️  API Key Required")
        print("=" * 60)
        print()
        print("Set your DeepSeek API key:")
        print("  export DEEPSEEK_API_KEY='your-api-key'")
        print()
        print("Or use --api-key:")
        print("  python -m janus_agent.main --api-key YOUR_KEY 'your question'")
        print()
        print("Get a key at: https://platform.deepseek.com")
        sys.exit(1)

    # Create and run agent
    agent = create_agent(
        model=args.model,
        temperature=args.temperature,
        verbose=not args.quiet,
    )
    agent.max_steps = args.max_steps

    result = agent.run(args.query)

    # Print final result if verbose mode obscured it
    if args.quiet:
        print()
        print("─" * 60)
        print(result)
        print("─" * 60)


if __name__ == "__main__":
    main()
