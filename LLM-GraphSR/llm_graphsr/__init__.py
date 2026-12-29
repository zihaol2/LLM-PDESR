"""LLM-graphsr: mechanism-guided symbolic discovery for PDEs and ODEs."""
from .config import SearchConfig
from .data import Trajectory
from .search import LLMGraphSRSearcher, SearchResult

__version__ = "1.0.0"
__all__ = ["LLMGraphSRSearcher", "SearchConfig", "SearchResult", "Trajectory"]
