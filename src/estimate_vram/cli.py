"""Command-line interface."""

import argparse
import json
import sys
from textwrap import dedent

from estimate_vram.constants import DEFAULT_CONTEXT_SIZE
from estimate_vram.core import Estimator, EstimatorConfig


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser."""

    epilog = dedent(f"""
        Examples:
        # Basic (context {DEFAULT_CONTEXT_SIZE} by default)
        %(prog)s -m ./model.gguf

        # Custom context
        %(prog)s -m ./model.gguf -c 32768

        # From HuggingFace
        %(prog)s \\
            --hf-repo "unsloth/GLM-4.7-Flash-GGUF" \\
            --hf-file "GLM-4.7-Flash-UD-Q4_K_XL.gguf"

        # Flash attention + quantized KV cache (saves VRAM)
        %(prog)s \\
            --hf-repo "unsloth/GLM-4.7-Flash-GGUF" \\
            --hf-file "GLM-4.7-Flash-UD-Q4_K_XL.gguf" \\
            -c 16384 -fa -ctk q8_0 -ctv q8_0

        # Find alternatives
        %(prog)s \\
            --hf-repo "unsloth/GLM-4.7-Flash-GGUF" \\
            --hf-file "GLM-4.7-Flash-UD-Q4_K_XL.gguf" \\
            --suggest-quants

        # MoE offload analysis
        %(prog)s \\
            --hf-repo "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF" \\
            --hf-file "Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf" \\
            --moe-offload
    """)

    parser = argparse.ArgumentParser(
        description='Estimate VRAM/RAM requirements for GGUF models.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )

    # Model source
    source = parser.add_argument_group('Model Source')
    source.add_argument('-m', '--path', help='Local GGUF file')
    source.add_argument('--url', help='URL to GGUF file')
    source.add_argument('--token', help='Bearer token')
    source.add_argument('--hf-repo', help='HuggingFace repository')
    source.add_argument('--hf-file', help='HuggingFace file')
    source.add_argument('--hf-token', help='HuggingFace token')
    source.add_argument('--ms-repo', help='ModelScope repository')
    source.add_argument('--ms-file', help='ModelScope file')
    source.add_argument('--ol-model', help='Ollama model')

    # Additional models
    extra = parser.add_argument_group('Additional Models')
    extra.add_argument('--draft-path', help='Draft model path')
    extra.add_argument('--mmproj-path', help='Multimodal projector path')
    extra.add_argument('--lora-path', action='append', help='LoRA adapter')

    # Context & batch
    ctx = parser.add_argument_group('Context & Batch')
    ctx.add_argument('-c', '--ctx-size', type=int, default=0, help=f'Context size (default: {DEFAULT_CONTEXT_SIZE})')
    ctx.add_argument('--in-max-ctx-size', action='store_true', help='Use model max context')
    ctx.add_argument('-b', '--batch-size', type=int, default=2048)
    ctx.add_argument('--ubatch-size', type=int, default=512)
    ctx.add_argument('--parallel', '-np', type=int, default=1)

    # KV cache
    kv = parser.add_argument_group('KV Cache')
    cache_types = ['f32', 'f16', 'bf16', 'q8_0', 'q4_0', 'q4_1', 'iq4_nl', 'q5_0', 'q5_1']
    kv.add_argument('-ctk', '--cache-type-k', default='f16', choices=cache_types)
    kv.add_argument('-ctv', '--cache-type-v', default='f16', choices=cache_types)

    # GPU options
    gpu = parser.add_argument_group('GPU Options')
    gpu.add_argument('-ngl', '--gpu-layers', type=int)
    gpu.add_argument('--gpu-layers-step', type=int, default=1)
    gpu.add_argument('-ts', '--tensor-split')
    gpu.add_argument('-sm', '--split-mode', choices=['layer', 'row', 'none'])
    gpu.add_argument('-mg', '--main-gpu', type=int)
    gpu.add_argument('--rpc')

    # Optimizations
    optim = parser.add_argument_group('Optimizations')
    optim.add_argument('-fa', '--flash-attn', action='store_true')
    optim.add_argument('--no-flash-attn', action='store_true')
    optim.add_argument('--mmap', action='store_true')
    optim.add_argument('--no-mmap', action='store_true')
    optim.add_argument('--no-kv-offload', action='store_true')

    # Analysis
    analysis = parser.add_argument_group('Analysis')
    analysis.add_argument('--suggest-quants', action='store_true', help='Suggest alternative quantizations')
    analysis.add_argument('--moe-offload', action='store_true', help='Show MoE offload options')

    # Output
    output = parser.add_argument_group('Output')
    output.add_argument('--json', action='store_true')
    output.add_argument('-v', '--verbose', action='store_true')
    output.add_argument('--show-all', action='store_true')
    output.add_argument('--ram-reserve', type=float, default=0.90)
    output.add_argument('--vram-reserve', type=float, default=0.95)
    output.add_argument('--no-command', action='store_true')

    return parser


def main() -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    # Check for model source
    has_source = any(
        [
            args.path,
            args.url,
            (args.hf_repo and args.hf_file),
            (args.ms_repo and args.ms_file),
            args.ol_model,
        ]
    )
    if not has_source:
        parser.error('Must specify model source')

    # Build config
    config = EstimatorConfig(
        path=args.path,
        url=args.url,
        token=args.token,
        hf_repo=args.hf_repo,
        hf_file=args.hf_file,
        hf_token=args.hf_token,
        ms_repo=args.ms_repo,
        ms_file=args.ms_file,
        ol_model=args.ol_model,
        draft_path=args.draft_path,
        mmproj_path=args.mmproj_path,
        lora_paths=args.lora_path,
        ctx_size=args.ctx_size,
        in_max_ctx_size=args.in_max_ctx_size,
        batch_size=args.batch_size,
        ubatch_size=args.ubatch_size,
        parallel=args.parallel,
        cache_type_k=args.cache_type_k,
        cache_type_v=args.cache_type_v,
        gpu_layers=args.gpu_layers,
        gpu_layers_step=args.gpu_layers_step,
        tensor_split=args.tensor_split,
        split_mode=args.split_mode,
        main_gpu=args.main_gpu,
        rpc=args.rpc,
        flash_attn=args.flash_attn,
        no_flash_attn=args.no_flash_attn,
        mmap=args.mmap,
        no_mmap=args.no_mmap,
        no_kv_offload=args.no_kv_offload,
        suggest_quants=args.suggest_quants,
        moe_offload=args.moe_offload,
        output_json=args.json,
        verbose=args.verbose,
        show_all=args.show_all,
        ram_reserve=args.ram_reserve,
        vram_reserve=args.vram_reserve,
        no_command=args.no_command,
    )

    # Run estimator
    estimator = Estimator(config)

    if args.json:
        result = estimator.get_raw_data()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    return estimator.run()


if __name__ == '__main__':
    sys.exit(main())
