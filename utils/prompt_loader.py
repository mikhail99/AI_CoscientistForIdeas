from pathlib import Path
from functools import lru_cache


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
PROMPTS_SEMANTIC_ENHANCED_DIR = Path(__file__).resolve().parent.parent / "prompts_semantic_enhanced"


@lru_cache(maxsize=None)
def load_task(agent: str) -> str:
    """Load the long task body for an agent from prompts/{agent}.task.txt.

    Falls back to empty string if missing, so headers in code still work.
    """
    path = PROMPTS_DIR / f"{agent}.task.txt"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def load_task_semantic_enhanced(agent: str) -> str:
    """Load the long task body for an agent from prompts_semantic_enhanced/{agent}.task.txt.

    Falls back to empty string if missing, so headers in code still work.
    """
    path = PROMPTS_SEMANTIC_ENHANCED_DIR / f"{agent}.task.txt"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")