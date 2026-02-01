"""MoE offload analysis."""

from typing import Any

from estimate_vram.models import MemoryConfig, MoEInfo, MoEOffloadConfig, SystemInfo


class MoEAnalyzer:
    """Analyzes MoE offload options."""

    @staticmethod
    def calculate_options(
        data: dict[str, Any],
        system: SystemInfo,
        ram_reserve: float = 0.90,
        vram_reserve: float = 0.95,
    ) -> list[MoEOffloadConfig]:
        """Calculate MoE offload options using -cmoe / -ncmoe."""
        arch = data.get('architecture', {})
        moe_info = MoEInfo.from_arch(arch)

        if not moe_info.is_moe:
            return []

        items = data.get('estimate', {}).get('items', [])
        if not items:
            return []

        # Get reference configs
        full_offload = None
        cpu_only = None

        for item in items:
            config = MemoryConfig.from_dict(item)
            if config.full_offloaded:
                full_offload = config
            if config.offload_layers == 0:
                cpu_only = config

        if not full_offload:
            full_offload = MemoryConfig.from_dict(items[-1])
        if not cpu_only:
            cpu_only = MemoryConfig.from_dict(items[0])

        available_ram = system.available_ram(ram_reserve)
        available_vram = system.available_vram(vram_reserve)

        if not available_vram:
            return []

        total_vram_full = full_offload.vram_nonuma[0] if full_offload.vram_nonuma else 0
        n_layers = moe_info.block_count

        if total_vram_full == 0 or n_layers == 0:
            return []

        # MoE experts ~70% of model size
        moe_fraction = 0.70
        base_vram = int(total_vram_full * (1 - moe_fraction))
        moe_vram_per_layer = int(total_vram_full * moe_fraction) // n_layers

        base_ram = int(total_vram_full * 0.05)
        moe_ram_per_layer = int(moe_vram_per_layer * 1.05)

        configs: list[MoEOffloadConfig] = []

        # Option: -cmoe (all MoE on CPU)
        vram_cmoe = base_vram
        ram_cmoe = base_ram + moe_ram_per_layer * n_layers
        fits_cmoe = vram_cmoe <= available_vram[0] and ram_cmoe <= available_ram

        configs.append(
            MoEOffloadConfig(
                n_cpu_moe=n_layers,
                all_moe_cpu=True,
                estimated_vram=vram_cmoe,
                estimated_ram=ram_cmoe,
                description='All MoE on CPU (-cmoe), attention on GPU',
                fits=fits_cmoe,
            )
        )

        # Options with -ncmoe N
        for n_cpu in range(n_layers - 1, -1, -1):
            n_gpu = n_layers - n_cpu

            vram = base_vram + moe_vram_per_layer * n_gpu
            ram = base_ram + moe_ram_per_layer * n_cpu

            fits = vram <= available_vram[0] and ram <= available_ram

            if n_cpu == 0:
                desc = 'All MoE on GPU (full offload)'
            else:
                desc = f'First {n_cpu} layers MoE on CPU, last {n_gpu} on GPU'

            configs.append(
                MoEOffloadConfig(
                    n_cpu_moe=n_cpu,
                    all_moe_cpu=False,
                    estimated_vram=vram,
                    estimated_ram=ram,
                    description=desc,
                    fits=fits,
                )
            )

        # Filter and sort (fewer layers on CPU = better performance)
        fitting = [c for c in configs if c.fits]
        fitting.sort(key=lambda c: c.n_cpu_moe)

        return fitting
