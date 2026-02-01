"""Command generation for llama-server."""

from dataclasses import dataclass

from estimate_vram.constants import DEFAULT_CONTEXT_SIZE
from estimate_vram.models import MemoryConfig, MoEOffloadConfig, QuantInfo


@dataclass
class CommandArgs:
    """Arguments for command generation."""

    path: str | None = None
    hf_repo: str | None = None
    hf_file: str | None = None
    ctx_size: int = 0
    flash_attn: bool = False
    cache_type_k: str = 'f16'
    cache_type_v: str = 'f16'


class CommandGenerator:
    """Generates llama-server commands."""

    @staticmethod
    def generate(
        args: CommandArgs,
        config: MemoryConfig | None = None,
        moe_config: MoEOffloadConfig | None = None,
        quant: QuantInfo | None = None,
        ngl: int | None = None,
    ) -> str:
        """Generate llama-server command."""
        parts = ['llama-server']

        # Model source
        if quant and args.hf_repo:
            parts.extend(['-hfr', args.hf_repo, '-hff', quant.filename])
        elif args.path:
            parts.extend(['-m', f'"{args.path}"'])
        elif args.hf_repo and args.hf_file:
            parts.extend(['-hfr', args.hf_repo, '-hff', args.hf_file])
        else:
            parts.extend(['-m', '"<model.gguf>"'])

        # GPU layers
        if ngl is not None:
            parts.extend(['-ngl', str(ngl)])
        elif config:
            parts.extend(['-ngl', str(config.offload_layers)])
        elif moe_config:
            parts.extend(['-ngl', '999'])
        else:
            parts.extend(['-ngl', '999'])

        # MoE offload
        if moe_config:
            if moe_config.all_moe_cpu:
                parts.append('-cmoe')
            elif moe_config.n_cpu_moe > 0:
                parts.extend(['-ncmoe', str(moe_config.n_cpu_moe)])

        # Context
        ctx = args.ctx_size if args.ctx_size > 0 else DEFAULT_CONTEXT_SIZE
        parts.extend(['-c', str(ctx)])

        # Flash attention
        if args.flash_attn or moe_config:
            parts.append('-fa')

        # KV cache
        if moe_config:
            parts.extend(['-ctk', 'q8_0', '-ctv', 'q8_0'])
        else:
            if args.cache_type_k != 'f16':
                parts.extend(['-ctk', args.cache_type_k])
            if args.cache_type_v != 'f16':
                parts.extend(['-ctv', args.cache_type_v])

        return ' '.join(parts)
