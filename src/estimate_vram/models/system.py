"""System information model."""

from dataclasses import dataclass


@dataclass
class SystemInfo:
    """System hardware information."""

    total_ram: int  # bytes
    vram_list: list[int]  # bytes per GPU
    gpu_names: list[str]

    @property
    def has_gpu(self) -> bool:
        return len(self.vram_list) > 0

    @property
    def total_vram(self) -> int:
        return sum(self.vram_list)

    def available_ram(self, reserve: float = 0.90) -> int:
        return int(self.total_ram * reserve)

    def available_vram(self, reserve: float = 0.95) -> list[int]:
        return [int(v * reserve) for v in self.vram_list]
