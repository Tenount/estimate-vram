"""Configuration analysis logic."""

from typing import Any

from estimate_vram.models import MemoryConfig, SystemInfo


class ConfigAnalyzer:
    """Analyzes and finds optimal configurations."""

    @staticmethod
    def find_optimal(
        estimate_data: dict[str, Any],
        system: SystemInfo,
        ram_reserve: float = 0.90,
        vram_reserve: float = 0.95,
    ) -> tuple[MemoryConfig | None, list[MemoryConfig]]:
        """
        Find optimal offload configuration.

        Returns:
            Tuple of (optimal_config, all_fitting_configs)

        """
        items = estimate_data.get('estimate', {}).get('items', [])
        if not items:
            return None, []

        available_ram = system.available_ram(ram_reserve)
        available_vram = system.available_vram(vram_reserve)

        fitting: list[MemoryConfig] = []

        for item in items:
            config = MemoryConfig.from_dict(item)

            if config.ram_nonuma > available_ram:
                continue

            vram_ok = True
            if available_vram and config.vram_nonuma:
                for i, vr in enumerate(config.vram_nonuma):
                    if i < len(available_vram) and vr > available_vram[i]:
                        vram_ok = False
                        break

            if vram_ok:
                fitting.append(config)

        if not fitting:
            return None, []

        # Sort: prefer full offload, then most layers
        fitting.sort(key=lambda c: (not c.full_offloaded, -c.offload_layers))

        return fitting[0], fitting
