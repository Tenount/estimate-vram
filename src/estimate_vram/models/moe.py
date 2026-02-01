"""MoE offload configuration model."""

from dataclasses import dataclass


@dataclass
class MoEOffloadConfig:
    """MoE offload configuration using -cmoe / -ncmoe."""

    n_cpu_moe: int  # layers with MoE on CPU (0 = all on GPU)
    all_moe_cpu: bool  # use -cmoe instead of -ncmoe
    estimated_vram: int
    estimated_ram: int
    description: str
    fits: bool = False
