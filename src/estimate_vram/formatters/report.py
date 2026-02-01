"""Report printing functions."""

import sys

from estimate_vram.constants import DEFAULT_CONTEXT_SIZE, LARGE_CONTEXT_WARNING
from estimate_vram.formatters.command import CommandArgs, CommandGenerator
from estimate_vram.formatters.units import format_bytes, format_context, format_parameters
from estimate_vram.models import (
    MemoryBreakdown,
    MemoryConfig,
    ModelInfo,
    MoEInfo,
    MoEOffloadConfig,
    QuantInfo,
    ReferenceData,
    SystemInfo,
)


class ReportPrinter:
    """Prints formatted reports."""

    @staticmethod
    def header(text: str, char: str = '=') -> None:
        """Print section header."""
        print(f'\n{char * 60}')
        print(f' {text}')
        print(f'{char * 60}')

    @staticmethod
    def system_info(system: SystemInfo, ram_reserve: float, vram_reserve: float) -> None:
        """Print system information."""
        ReportPrinter.header('SYSTEM INFORMATION')
        print(f'  Total RAM:     {format_bytes(system.total_ram)}')
        print(f'  Available RAM: {format_bytes(system.available_ram(ram_reserve))} ({ram_reserve * 100:.0f}%)')

        if system.has_gpu:
            print()
            for i, (vram, name) in enumerate(zip(system.vram_list, system.gpu_names, strict=False)):
                avail = int(vram * vram_reserve)
                print(f'  GPU[{i}]: {name}')
                print(f'    Total VRAM:     {format_bytes(vram)}')
                print(f'    Available VRAM: {format_bytes(avail)} ({vram_reserve * 100:.0f}%)')
        else:
            print('\n  No GPU detected')

    @staticmethod
    def model_info(model: ModelInfo, ref: ReferenceData) -> None:
        """Print model information."""
        ReportPrinter.header('MODEL INFORMATION')
        print(f'  Name:           {model.name}')
        print(f'  Architecture:   {model.architecture}')
        print(f'  Parameters:     {format_parameters(model.parameters)}')
        print(f'  BPW:            {model.bpw:.2f}' if model.bpw > 0 else '  BPW:            unknown')
        print(f'  Quantization:   {model.quantization}')
        print(f'  Max Context:    {format_context(model.context_length)}')
        print(f'  Embedding:      {model.embedding_length}')
        print(f'  Attn Heads:     {model.attention_heads}')
        print(f'  KV Heads:       {model.arch_info.attention_head_count_kv}')
        print(f'  Layers:         {model.block_count}')
        print(f'  File Size:      {format_bytes(model.file_size)}')

        if model.moe_info.is_moe:
            print('\n  [MoE Architecture]')
            print(f'    Experts:      {model.moe_info.expert_count}')
            print(f'    Active:       {model.moe_info.expert_used_count}')

        if ref.context_size > 0:
            print(f'\n  [Estimate for context: {format_context(ref.context_size)}]')
            if ref.context_size > LARGE_CONTEXT_WARNING:
                print(f'    ⚠ Large context! Use -c {DEFAULT_CONTEXT_SIZE} for less memory')

    @staticmethod
    def kv_cache_info(kv_size: int, context: int, cache_k: str, cache_v: str) -> None:
        """Print KV cache information."""
        print(f'\n  [KV Cache: {format_bytes(kv_size)} @ {format_context(context)} ctx, {cache_k}/{cache_v}]')

    @staticmethod
    def memory_breakdown(breakdown: MemoryBreakdown, label: str = 'VRAM') -> None:
        """Print memory breakdown."""
        print(f'\n  [{label} Breakdown]')
        print(f'    Model weights:   {format_bytes(breakdown.model_weights)}')
        print(f'    KV cache:        {format_bytes(breakdown.kv_cache)}')
        print(f'    Compute buffer:  {format_bytes(breakdown.compute_buffer)}')
        print('    ─────────────────────────')
        print(f'    Total:           {format_bytes(breakdown.total)}')

    @staticmethod
    def config(
        cfg: MemoryConfig,
        system: SystemInfo,
        breakdown: MemoryBreakdown | None = None,
        label: str = '',
    ) -> None:
        """Print memory configuration."""
        prefix = f'[{label}] ' if label else ''
        status = '✓ FULL' if cfg.full_offloaded else f'{cfg.offload_layers} layers'
        print(f'\n{prefix}Offload: {status}')

        # RAM
        if cfg.full_offloaded:
            print(f'  RAM Required:  {format_bytes(cfg.ram_nonuma)} (minimal, model on GPU)')
        else:
            print(f'  RAM Required:  {format_bytes(cfg.ram_nonuma)}')
            if cfg.ram_nonuma > 0:
                print('    └─ layers on CPU + buffers')

        # VRAM
        for i, vram in enumerate(cfg.vram_nonuma):
            name = system.gpu_names[i] if i < len(system.gpu_names) else f'GPU[{i}]'
            pct = ''
            if i < len(system.vram_list) and system.vram_list[i] > 0:
                pct = f' ({vram / system.vram_list[i] * 100:.1f}%)'
            print(f'  VRAM[{i}] ({name}): {format_bytes(vram)}{pct}')

        if breakdown and cfg.full_offloaded:
            ReportPrinter.memory_breakdown(breakdown)

    @staticmethod
    def no_config_found(cfg: MemoryConfig | None, available_ram: int) -> None:
        """Print message when no suitable configuration found."""
        ReportPrinter.header('NO SUITABLE CONFIGURATION FOUND', '!')
        print('  Model does not fit in available resources.')

        if cfg:
            print('\n  Minimum (CPU-only):')
            print(f'    RAM needed:    {format_bytes(cfg.ram_nonuma)}')
            print('      └─ model weights + KV cache + compute buffers')
            print(f'    RAM available: {format_bytes(available_ram)}')
            if cfg.ram_nonuma > available_ram:
                print(f'    RAM deficit:   {format_bytes(cfg.ram_nonuma - available_ram)}')

    @staticmethod
    def moe_options(
        configs: list[MoEOffloadConfig],
        moe_info: MoEInfo,
        cmd_args: CommandArgs,
    ) -> None:
        """Print MoE offload options."""
        ReportPrinter.header('MoE OFFLOAD OPTIONS')

        if not configs:
            print('  No viable MoE offload configurations found')
            return

        print(f'  Experts: {moe_info.expert_count} total, {moe_info.expert_used_count} active')
        print(f'  Layers: {moe_info.block_count}')
        print('\n  Using llama.cpp options: -cmoe (all MoE on CPU) or -ncmoe N (first N layers)\n')

        for i, cfg in enumerate(configs[:5]):
            # Performance indicator
            if cfg.n_cpu_moe == 0:
                perf = '🚀 Best (all MoE on GPU)'
            elif cfg.n_cpu_moe <= moe_info.block_count * 0.25:
                perf = '⚡ Good'
            elif cfg.n_cpu_moe <= moe_info.block_count * 0.5:
                perf = '🐢 Moderate'
            else:
                perf = '🐌 Slow'

            n_gpu = moe_info.block_count - cfg.n_cpu_moe

            print(f'  Option {i + 1}: {cfg.description}')
            print(f'    {perf}')
            print(f'    VRAM: ~{format_bytes(cfg.estimated_vram)}')
            print(f'      └─ attention + {n_gpu} layers MoE')
            print(f'    RAM:  ~{format_bytes(cfg.estimated_ram)}')
            if cfg.n_cpu_moe > 0:
                print(f'      └─ {cfg.n_cpu_moe} layers MoE weights')

            cmd = CommandGenerator.generate(cmd_args, moe_config=cfg)
            print(f'\n    📋 {cmd}')
            print()

    @staticmethod
    def quant_suggestions(
        quants: list[QuantInfo],
        fitting_vram: list[QuantInfo],
        fitting_ram: list[QuantInfo],
        current_file: str,
        target_context: int,
        cmd_args: CommandArgs,
    ) -> None:
        """Print quantization suggestions."""
        ReportPrinter.header('ALTERNATIVE QUANTIZATIONS')

        if not quants:
            print('  No GGUF model files found in repository')
            print('  (imatrix, mmproj, lora files excluded)')
            return

        print(f'  Found {len(quants)} model files in repository')
        print(f'  Reference: {current_file}')
        print(f'  Estimated for context: {format_context(target_context)}\n')

        if fitting_vram:
            print('  ✓ Fits in VRAM (full GPU offload):')
            for q in fitting_vram[:5]:
                print(f'    • {q.quant_type:12} {q.size_gib:6.2f} GiB → ~{format_bytes(q.estimated_vram)} VRAM')
                print(f'      {q.filename}')
            if len(fitting_vram) > 5:
                print(f'    ... and {len(fitting_vram) - 5} more')

            best = fitting_vram[0]
            print('\n  📋 Best quality (full GPU offload):')
            cmd = CommandGenerator.generate(cmd_args, quant=best, ngl=999)
            print(f'     {cmd}')
            print()

        if fitting_ram:
            print('  ⚠ Fits in RAM only (CPU inference, slow):')
            for q in fitting_ram[:3]:
                print(f'    • {q.quant_type:12} {q.size_gib:6.2f} GiB → ~{format_bytes(q.estimated_ram)} RAM')
                print(f'      {q.filename}')
            if len(fitting_ram) > 3:
                print(f'    ... and {len(fitting_ram) - 3} more')
            print()

        if not fitting_vram and not fitting_ram:
            print('  ✗ No quantization fits with this context size')
            print('\n  Try reducing context: -c 4096 or -c 2048')

    @staticmethod
    def recommended_command(cmd: str, label: str = 'RECOMMENDED COMMAND') -> None:
        """Print recommended command."""
        ReportPrinter.header(label, '-')
        print(f'  {cmd}')

    @staticmethod
    def scanning_repo() -> None:
        """Print scanning message."""
        print('\n  Scanning repository...', file=sys.stderr)
