"""Memory calculation logic."""

from estimate_vram.constants import KV_CACHE_BYTES
from estimate_vram.models import ArchInfo, MemoryBreakdown


class MemoryAnalyzer:
    """Analyzes memory requirements."""

    @staticmethod
    def calculate_kv_cache(
        arch_info: ArchInfo,
        context_size: int,
        cache_type_k: str = 'f16',
        cache_type_v: str = 'f16',
    ) -> int:
        """Calculate KV cache size in bytes."""
        n_layers = arch_info.block_count
        n_kv_heads = arch_info.attention_head_count_kv
        head_dim_k = arch_info.attention_key_length
        head_dim_v = arch_info.attention_value_length

        bytes_k = KV_CACHE_BYTES.get(cache_type_k, 2.0)
        bytes_v = KV_CACHE_BYTES.get(cache_type_v, 2.0)

        k_cache = n_layers * n_kv_heads * head_dim_k * context_size * bytes_k
        v_cache = n_layers * n_kv_heads * head_dim_v * context_size * bytes_v

        return int(k_cache + v_cache)

    @staticmethod
    def calculate_breakdown(
        file_size: int,
        arch_info: ArchInfo,
        context: int,
        cache_type_k: str,
        cache_type_v: str,
    ) -> MemoryBreakdown:
        """Calculate detailed memory breakdown."""
        kv_cache = MemoryAnalyzer.calculate_kv_cache(arch_info, context, cache_type_k, cache_type_v)
        compute_buffer = int(file_size * 0.08)

        return MemoryBreakdown(
            model_weights=file_size,
            kv_cache=kv_cache,
            compute_buffer=compute_buffer,
        )

    @staticmethod
    def estimate_for_quant(
        file_size: int,
        arch_info: ArchInfo,
        context: int,
        cache_type_k: str,
        cache_type_v: str,
    ) -> tuple[int, int]:
        """
        Estimate RAM and VRAM for a quantization.

        Returns:
            Tuple of (estimated_ram, estimated_vram)

        """
        breakdown = MemoryAnalyzer.calculate_breakdown(file_size, arch_info, context, cache_type_k, cache_type_v)

        estimated_vram = breakdown.total
        estimated_ram = int(file_size * 1.1) + breakdown.kv_cache + breakdown.compute_buffer

        return estimated_ram, estimated_vram
