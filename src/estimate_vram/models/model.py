"""Model information data classes."""

from dataclasses import dataclass
from typing import Any


@dataclass
class MoEInfo:
    """Mixture of Experts architecture info."""

    is_moe: bool = False
    expert_count: int = 0
    expert_used_count: int = 0
    block_count: int = 0

    @classmethod
    def from_arch(cls, arch: dict[str, Any]) -> 'MoEInfo':
        expert_count = arch.get('expertCount', 0)
        return cls(
            is_moe=expert_count > 0,
            expert_count=expert_count,
            expert_used_count=arch.get('expertUsedCount', 0),
            block_count=arch.get('blockCount', 0),
        )


@dataclass
class ArchInfo:
    """Architecture parameters for KV cache calculation."""

    block_count: int
    attention_head_count_kv: int
    attention_key_length: int
    attention_value_length: int

    @classmethod
    def from_dict(cls, arch: dict[str, Any]) -> 'ArchInfo':
        return cls(
            block_count=arch.get('blockCount', 0),
            attention_head_count_kv=arch.get('attentionHeadCountKV', arch.get('attentionHeadCount', 0)),
            attention_key_length=arch.get('attentionKeyLength', 128),
            attention_value_length=arch.get('attentionValueLength', 128),
        )


@dataclass
class ModelInfo:
    """Complete model information."""

    name: str
    architecture: str
    parameters: int
    bpw: float
    quantization: str
    context_length: int
    embedding_length: int
    attention_heads: int
    block_count: int
    file_size: int
    model_size: int
    moe_info: MoEInfo
    arch_info: ArchInfo

    @classmethod
    def from_gguf_data(cls, data: dict[str, Any]) -> 'ModelInfo':
        arch = data.get('architecture', {})
        metadata = data.get('metadata', {})

        return cls(
            name=metadata.get('name', 'unknown'),
            architecture=arch.get('architecture', metadata.get('architecture', 'unknown')),
            parameters=metadata.get('parameters', 0),
            bpw=metadata.get('bitsPerWeight', 0.0),
            quantization=metadata.get('fileTypeDetail', str(metadata.get('fileType', 'unknown'))),
            context_length=arch.get('maximumContextLength', arch.get('contextLength', 0)),
            embedding_length=arch.get('embeddingLength', 0),
            attention_heads=arch.get('attentionHeadCount', 0),
            block_count=arch.get('blockCount', 0),
            file_size=metadata.get('fileSize', 0),
            model_size=metadata.get('size', 0),
            moe_info=MoEInfo.from_arch(arch),
            arch_info=ArchInfo.from_dict(arch),
        )


@dataclass
class ReferenceData:
    """Reference data from gguf-parser for calculations."""

    file_size: int
    model_size: int
    ram_cpu_only: int
    vram_full_offload: int
    context_size: int
    block_count: int

    @classmethod
    def from_gguf_data(cls, data: dict[str, Any], file_size_hint: int = 0) -> 'ReferenceData':
        arch = data.get('architecture', {})
        metadata = data.get('metadata', {})
        estimate = data.get('estimate', {})
        items = estimate.get('items', [])

        file_size = metadata.get('fileSize', 0) or file_size_hint
        model_size = metadata.get('size', 0) or file_size
        context_size = estimate.get('contextSize', 0)

        ram_cpu_only = items[0].get('ram', {}).get('nonuma', 0) if items else 0

        vram_full_offload = 0
        for item in items:
            if item.get('fullOffloaded'):
                vrams = item.get('vrams', [])
                if vrams:
                    vram_full_offload = vrams[0].get('nonuma', 0)
                break

        if vram_full_offload == 0 and items:
            vrams = items[-1].get('vrams', [])
            if vrams:
                vram_full_offload = vrams[0].get('nonuma', 0)

        return cls(
            file_size=file_size,
            model_size=model_size,
            ram_cpu_only=ram_cpu_only,
            vram_full_offload=vram_full_offload,
            context_size=context_size,
            block_count=arch.get('blockCount', 0),
        )
