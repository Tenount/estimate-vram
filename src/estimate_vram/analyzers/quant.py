"""Quantization analysis."""

from estimate_vram.analyzers.memory import MemoryAnalyzer
from estimate_vram.models import ArchInfo, QuantInfo, SystemInfo


class QuantAnalyzer:
    """Analyzes quantization options."""

    @staticmethod
    def find_fitting(
        quants: list[QuantInfo],
        system: SystemInfo,
        arch_info: ArchInfo,
        current_filename: str,
        target_context: int,
        cache_type_k: str,
        cache_type_v: str,
        ram_reserve: float = 0.90,
        vram_reserve: float = 0.95,
    ) -> tuple[list[QuantInfo], list[QuantInfo]]:
        """
        Find quantizations that fit in available memory.

        Returns:
            Tuple of (fitting_vram, fitting_ram_only)

        """
        available_ram = system.available_ram(ram_reserve)
        available_vram = system.available_vram(vram_reserve)

        fitting_vram: list[QuantInfo] = []
        fitting_ram: list[QuantInfo] = []

        for quant in quants:
            is_current = quant.filename == current_filename

            quant.estimated_ram, quant.estimated_vram = MemoryAnalyzer.estimate_for_quant(
                quant.size_bytes, arch_info, target_context, cache_type_k, cache_type_v
            )

            if available_vram and quant.estimated_vram <= available_vram[0]:
                quant.fits_vram = True
                if not is_current:
                    fitting_vram.append(quant)
            elif quant.estimated_ram <= available_ram:
                quant.fits_ram = True
                if not is_current:
                    fitting_ram.append(quant)

        return fitting_vram, fitting_ram
