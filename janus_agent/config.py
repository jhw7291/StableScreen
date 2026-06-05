"""Global configuration for JanusAgent."""
import os

# Base directories
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATABASE_DIR = os.path.join(ROOT_DIR, "janus_agent", "database")
LITERATURE_DIR = os.path.join(ROOT_DIR, "janus_agent", "literature_store")

config = {
    # LLM settings
    "model": os.environ.get("JANUS_MODEL", "deepseek-chat"),
    "temperature": float(os.environ.get("JANUS_TEMPERATURE", "0.0")),
    "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
    "api_base": os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com"),

    # Agent settings
    "verbose": True,
    "max_iterations": 10,
    "handle_errors": True,
    "search_internet": False,

    # Database paths
    "janus_db_path": os.path.join(DATABASE_DIR, "janus_materials.db"),
    "app_requirements_path": os.path.join(DATABASE_DIR, "app_requirements.xlsx"),

    # Literature store
    "chroma_persist_dir": os.path.join(LITERATURE_DIR, "chroma_db"),
    "literature_collection": "janus_papers",

    # Tool-specific settings
    "top_n_results": 20,
    "default_stability_threshold": 0.2,  # eV/atom for e_above_hull
}
