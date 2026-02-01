"""gguf-parser CLI integration."""

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

from estimate_vram.constants import DEFAULT_CONTEXT_SIZE


@dataclass
class GGUFParserArgs:
    """Arguments for gguf-parser."""

    # Model source
    path: str | None = None
    url: str | None = None
    token: str | None = None
    hf_repo: str | None = None
    hf_file: str | None = None
    hf_token: str | None = None
    ms_repo: str | None = None
    ms_file: str | None = None
    ol_model: str | None = None

    # Additional models
    draft_path: str | None = None
    mmproj_path: str | None = None
    lora_paths: list[str] | None = None

    # Context & batch
    ctx_size: int = 0
    in_max_ctx_size: bool = False
    batch_size: int = 2048
    ubatch_size: int = 512
    parallel: int = 1

    # KV cache
    cache_type_k: str = 'f16'
    cache_type_v: str = 'f16'

    # GPU
    gpu_layers: int | None = None
    gpu_layers_step: int = 1
    tensor_split: str | None = None
    split_mode: str | None = None
    main_gpu: int | None = None
    rpc: str | None = None

    # Optimizations
    flash_attn: bool = False
    no_flash_attn: bool = False
    mmap: bool = False
    no_mmap: bool = False
    no_kv_offload: bool = False


class GGUFParser:
    """Wrapper for gguf-parser CLI tool."""

    @staticmethod
    def is_available() -> bool:
        """Check if gguf-parser is installed."""
        return shutil.which('gguf-parser') is not None

    @staticmethod
    def run(args: GGUFParserArgs, verbose: bool = False) -> dict[str, Any]:
        """Run gguf-parser and return parsed JSON output."""
        cmd = GGUFParser._build_command(args)

        if verbose:
            print(f'\n[CMD] {" ".join(cmd)}\n', file=sys.stderr)

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return json.loads(result.stdout)  # type: ignore
        except subprocess.CalledProcessError as e:
            print(f'Error running gguf-parser: {e.returncode}', file=sys.stderr)
            if e.stderr:
                print(f'stderr: {e.stderr}', file=sys.stderr)
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f'Failed to parse JSON: {e}', file=sys.stderr)
            sys.exit(1)

    @staticmethod
    def _build_command(args: GGUFParserArgs) -> list[str]:
        """Build gguf-parser command line."""
        cmd = ['gguf-parser', '--json', '--json-pretty=false']

        # Model source
        if args.path:
            cmd.append(f'--path={args.path}')
        elif args.url:
            cmd.append(f'--url={args.url}')
            if args.token:
                cmd.append(f'--token={args.token}')
        elif args.hf_repo and args.hf_file:
            cmd.extend([f'--hf-repo={args.hf_repo}', f'--hf-file={args.hf_file}'])
            if args.hf_token:
                cmd.append(f'--hf-token={args.hf_token}')
        elif args.ms_repo and args.ms_file:
            cmd.extend([f'--ms-repo={args.ms_repo}', f'--ms-file={args.ms_file}'])
        elif args.ol_model:
            cmd.append(f'--ol-model={args.ol_model}')

        # Additional models
        if args.draft_path:
            cmd.append(f'--draft-path={args.draft_path}')
        if args.mmproj_path:
            cmd.append(f'--mmproj-path={args.mmproj_path}')
        if args.lora_paths:
            for lora in args.lora_paths:
                cmd.append(f'--lora-path={lora}')

        # GPU layers
        if args.gpu_layers_step:
            cmd.append(f'--gpu-layers-step={args.gpu_layers_step}')
        if args.gpu_layers is not None:
            cmd.append(f'--gpu-layers={args.gpu_layers}')

        # Context
        ctx = args.ctx_size if args.ctx_size > 0 else DEFAULT_CONTEXT_SIZE
        cmd.append(f'--ctx-size={ctx}')

        if args.in_max_ctx_size:
            cmd.append('--in-max-ctx-size')

        # Batch settings
        cmd.extend(
            [
                f'--batch-size={args.batch_size}',
                f'--ubatch-size={args.ubatch_size}',
                f'--parallel-size={args.parallel}',
                f'--cache-type-k={args.cache_type_k}',
                f'--cache-type-v={args.cache_type_v}',
            ]
        )

        # Optimizations
        if args.flash_attn:
            cmd.append('--flash-attention')
        elif args.no_flash_attn:
            cmd.append('--no-flash-attention')

        if args.mmap:
            cmd.append('--mmap')
        elif args.no_mmap:
            cmd.append('--no-mmap')

        if args.no_kv_offload:
            cmd.append('--no-kv-offload')

        # Multi-GPU
        if args.tensor_split:
            cmd.append(f'--tensor-split={args.tensor_split}')
        if args.split_mode:
            cmd.append(f'--split-mode={args.split_mode}')
        if args.main_gpu is not None:
            cmd.append(f'--main-gpu={args.main_gpu}')
        if args.rpc:
            cmd.append(f'--rpc={args.rpc}')

        return cmd
