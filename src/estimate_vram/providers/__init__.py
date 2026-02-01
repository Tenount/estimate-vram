"""Data providers for estimate_vram."""

from estimate_vram.providers.gguf_parser import GGUFParser
from estimate_vram.providers.huggingface import HuggingFaceProvider
from estimate_vram.providers.system import SystemDetector

__all__ = [
    'GGUFParser',
    'HuggingFaceProvider',
    'SystemDetector',
]
