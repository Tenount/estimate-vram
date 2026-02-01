"""Memory configuration models."""

from dataclasses import dataclass
from typing import Any


@dataclass
class MemoryConfig:
    """Memory usage configuration for a specific offload setup."""

    offload_layers: int
    full_offloaded: bool
    ram_nonuma: int
    ram_uma: int
    vram_nonuma: list[int]
    vram_uma: list[int]

    @classmethod
    def from_dict(cls, item: dict[str, Any]) -> 'MemoryConfig':
        vrams = item.get('vrams', [])
        return cls(
            offload_layers=item.get('offloadLayers', 0),
            full_offloaded=item.get('fullOffloaded', False),
            ram_nonuma=item.get('ram', {}).get('nonuma', 0),
            ram_uma=item.get('ram', {}).get('uma', 0),
            vram_nonuma=[v.get('nonuma', 0) for v in vrams],
            vram_uma=[v.get('uma', 0) for v in vrams],
        )


@dataclass
class MemoryBreakdown:
    """Detailed memory usage breakdown."""

    model_weights: int
    kv_cache: int
    compute_buffer: int

    @property
    def total(self) -> int:
        return self.model_weights + self.kv_cache + self.compute_buffer
