"""Core estimator logic."""

import sys
from dataclasses import dataclass
from typing import Any

from estimate_vram.analyzers import ConfigAnalyzer, MemoryAnalyzer, MoEAnalyzer, QuantAnalyzer
from estimate_vram.constants import DEFAULT_CONTEXT_SIZE
from estimate_vram.formatters import CommandGenerator, ReportPrinter, format_bytes
from estimate_vram.formatters.command import CommandArgs
from estimate_vram.models import MemoryConfig, ModelInfo, ReferenceData
from estimate_vram.providers import GGUFParser, HuggingFaceProvider, SystemDetector
from estimate_vram.providers.gguf_parser import GGUFParserArgs


@dataclass
class EstimatorConfig:
    """Configuration for the estimator."""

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

    # Analysis
    suggest_quants: bool = False
    moe_offload: bool = False

    # Output
    output_json: bool = False
    verbose: bool = False
    show_all: bool = False
    ram_reserve: float = 0.90
    vram_reserve: float = 0.95
    no_command: bool = False

    @property
    def target_context(self) -> int:
        return self.ctx_size if self.ctx_size > 0 else DEFAULT_CONTEXT_SIZE


class Estimator:
    """Main estimator class."""

    def __init__(self, config: EstimatorConfig):
        self.config = config
        self._data: dict[str, Any] | None = None

    def get_raw_data(self) -> dict[str, Any]:
        """Get raw data from gguf-parser."""
        if self._data is None:
            self._data = self._fetch_data()
        return self._data

    def run(self) -> int:
        """Run the estimation and print report."""
        # Check gguf-parser
        if not GGUFParser.is_available():
            print('Error: gguf-parser not found', file=sys.stderr)
            print('Install: https://github.com/gpustack/gguf-parser-go', file=sys.stderr)
            return 1

        # Detect system
        system = SystemDetector.detect()

        # Fetch data
        data = self.get_raw_data()

        # Get file size hint
        file_size_hint = 0
        if self.config.hf_repo and self.config.hf_file:
            hf = HuggingFaceProvider(self.config.hf_token)
            file_size_hint = hf.get_file_size(self.config.hf_repo, self.config.hf_file)

        # Parse model info
        model = ModelInfo.from_gguf_data(data)
        ref = ReferenceData.from_gguf_data(data, file_size_hint)

        # Calculate memory breakdown
        file_size = model.file_size or ref.file_size
        breakdown = MemoryAnalyzer.calculate_breakdown(
            file_size,
            model.arch_info,
            self.config.target_context,
            self.config.cache_type_k,
            self.config.cache_type_v,
        )

        if self.config.verbose:
            print(
                f'\n  [Debug] file={format_bytes(ref.file_size)}, '
                f'kv={format_bytes(breakdown.kv_cache)}, '
                f'compute={format_bytes(breakdown.compute_buffer)}',
                file=sys.stderr,
            )

        # Print system info
        ReportPrinter.system_info(system, self.config.ram_reserve, self.config.vram_reserve)

        # Print model info
        ReportPrinter.model_info(model, ref)
        ReportPrinter.kv_cache_info(
            breakdown.kv_cache,
            self.config.target_context,
            self.config.cache_type_k,
            self.config.cache_type_v,
        )

        # Find optimal config
        optimal, all_fitting = ConfigAnalyzer.find_optimal(
            data, system, self.config.ram_reserve, self.config.vram_reserve
        )

        # Show all configs if requested
        if self.config.show_all and all_fitting:
            ReportPrinter.header('ALL FITTING CONFIGURATIONS', '-')
            for i, cfg in enumerate(all_fitting[:10]):
                ReportPrinter.config(cfg, system, label=f'#{i + 1}')

        # Command args for generation
        cmd_args = CommandArgs(
            path=self.config.path,
            hf_repo=self.config.hf_repo,
            hf_file=self.config.hf_file,
            ctx_size=self.config.ctx_size,
            flash_attn=self.config.flash_attn,
            cache_type_k=self.config.cache_type_k,
            cache_type_v=self.config.cache_type_v,
        )

        best_moe = None

        if optimal:
            ReportPrinter.header('OPTIMAL CONFIGURATION')
            bd = breakdown if optimal.full_offloaded else None
            ReportPrinter.config(optimal, system, breakdown=bd, label='✓ OPTIMAL')

            if not self.config.no_command:
                cmd = CommandGenerator.generate(cmd_args, config=optimal)
                ReportPrinter.recommended_command(cmd)
        else:
            items = data.get('estimate', {}).get('items', [])
            min_cfg = MemoryConfig.from_dict(items[0]) if items else None
            ReportPrinter.no_config_found(min_cfg, system.available_ram(self.config.ram_reserve))

        # MoE offload analysis
        if model.moe_info.is_moe and (self.config.moe_offload or not optimal):
            moe_configs = MoEAnalyzer.calculate_options(data, system, self.config.ram_reserve, self.config.vram_reserve)
            if moe_configs:
                ReportPrinter.moe_options(moe_configs, model.moe_info, cmd_args)
                best_moe = moe_configs[0]

        # Quantization suggestions
        if self.config.suggest_quants or (not optimal and self.config.hf_repo):
            if self.config.hf_repo:
                ReportPrinter.scanning_repo()
                hf = HuggingFaceProvider(self.config.hf_token)
                quants = hf.scan_for_quants(self.config.hf_repo)

                if quants:
                    fitting_vram, fitting_ram = QuantAnalyzer.find_fitting(
                        quants,
                        system,
                        model.arch_info,
                        self.config.hf_file or '',
                        self.config.target_context,
                        self.config.cache_type_k,
                        self.config.cache_type_v,
                        self.config.ram_reserve,
                        self.config.vram_reserve,
                    )
                    ReportPrinter.quant_suggestions(
                        quants,
                        fitting_vram,
                        fitting_ram,
                        self.config.hf_file or '',
                        self.config.target_context,
                        cmd_args,
                    )

        # Final recommendation
        if not optimal and best_moe and not self.config.no_command:
            ReportPrinter.header('RECOMMENDED SOLUTION')
            print(f'  Use MoE offload: {best_moe.description}')
            cmd = CommandGenerator.generate(cmd_args, moe_config=best_moe)
            print(f'\n  📋 {cmd}')

        return 0 if (optimal or best_moe) else 1

    def _fetch_data(self) -> dict[str, Any]:
        """Fetch data from gguf-parser."""
        args = GGUFParserArgs(
            path=self.config.path,
            url=self.config.url,
            token=self.config.token,
            hf_repo=self.config.hf_repo,
            hf_file=self.config.hf_file,
            hf_token=self.config.hf_token,
            ms_repo=self.config.ms_repo,
            ms_file=self.config.ms_file,
            ol_model=self.config.ol_model,
            draft_path=self.config.draft_path,
            mmproj_path=self.config.mmproj_path,
            lora_paths=self.config.lora_paths,
            ctx_size=self.config.ctx_size,
            in_max_ctx_size=self.config.in_max_ctx_size,
            batch_size=self.config.batch_size,
            ubatch_size=self.config.ubatch_size,
            parallel=self.config.parallel,
            cache_type_k=self.config.cache_type_k,
            cache_type_v=self.config.cache_type_v,
            gpu_layers=self.config.gpu_layers,
            gpu_layers_step=self.config.gpu_layers_step,
            tensor_split=self.config.tensor_split,
            split_mode=self.config.split_mode,
            main_gpu=self.config.main_gpu,
            rpc=self.config.rpc,
            flash_attn=self.config.flash_attn,
            no_flash_attn=self.config.no_flash_attn,
            mmap=self.config.mmap,
            no_mmap=self.config.no_mmap,
            no_kv_offload=self.config.no_kv_offload,
        )

        return GGUFParser.run(args, self.config.verbose)
