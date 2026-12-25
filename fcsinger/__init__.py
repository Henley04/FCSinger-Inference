"""FCSinger inference package."""
from .config import load_config
from .system import FCSingerSystem
from .byol_ref import BYOLReferenceEncoder

__all__ = ["load_config", "FCSingerSystem", "BYOLReferenceEncoder"]
