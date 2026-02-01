"""Quantization information model."""

from dataclasses import dataclass, field


@dataclass
class QuantInfo:
    """Information about a quantized model file."""

    filename: str
    size_bytes: int
    quant_type: str
    bpw_estimate: float
    repo: str = ''
    is_main_model: bool = True
    estimated_ram: int = field(default=0, compare=False)
    estimated_vram: int = field(default=0, compare=False)
    fits_vram: bool = field(default=False, compare=False)
    fits_ram: bool = field(default=False, compare=False)

    @property
    def size_gib(self) -> float:
        return self.size_bytes / (1024**3)
