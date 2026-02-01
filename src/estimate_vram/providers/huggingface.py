"""HuggingFace API integration."""

import json
import re
import urllib.error
import urllib.request
from typing import Any

from estimate_vram.constants import EXCLUDED_FILE_PATTERNS, QUANT_BPW, QUANT_QUALITY_ORDER
from estimate_vram.models import QuantInfo


class HuggingFaceProvider:
    """Provides data from HuggingFace API."""

    BASE_URL = 'https://huggingface.co/api/models'

    def __init__(self, token: str | None = None):
        self.token = token

    def fetch_repo_files(self, repo_id: str) -> list[dict[str, Any]]:
        """Fetch file list from a HuggingFace repository."""
        url = f'{self.BASE_URL}/{repo_id}/tree/main'
        headers = {'User-Agent': 'estimate-vram/1.0'}

        if self.token:
            headers['Authorization'] = f'Bearer {self.token}'

        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode())  # type: ignore
        except Exception:
            return []

    def get_file_size(self, repo_id: str, filename: str) -> int:
        """Get size of a specific file in bytes."""
        files = self.fetch_repo_files(repo_id)
        for f in files:
            if f.get('path') == filename:
                return f.get('size', 0)  # type: ignore
        return 0

    def scan_for_quants(self, repo_id: str) -> list[QuantInfo]:
        """Scan repository for quantized model files."""
        files = self.fetch_repo_files(repo_id)
        quants: list[QuantInfo] = []

        for f in files:
            if f.get('type') != 'file':
                continue

            filename = f.get('path', '')
            if not filename.lower().endswith('.gguf'):
                continue

            if self._is_excluded(filename):
                continue

            size_bytes = f.get('size', 0)
            quant_type = self._extract_quant_type(filename)

            if quant_type and size_bytes > 100_000_000:
                quants.append(
                    QuantInfo(
                        filename=filename,
                        size_bytes=size_bytes,
                        quant_type=quant_type,
                        bpw_estimate=self._get_bpw(quant_type),
                        repo=repo_id,
                        is_main_model=True,
                    )
                )

        quants.sort(key=self._quality_key)
        return quants

    @staticmethod
    def _is_excluded(filename: str) -> bool:
        """Check if file should be excluded."""
        filename_lower = filename.lower()
        return any(re.search(p, filename_lower) for p in EXCLUDED_FILE_PATTERNS)

    @staticmethod
    def _extract_quant_type(filename: str) -> str | None:
        """Extract quantization type from filename."""
        name = filename.upper().replace('.GGUF', '')
        patterns = [
            r'(IQ[1-4]_[A-Z]+)',
            r'(Q[2-8]_K_[A-Z]+)',
            r'(Q[2-8]_K)',
            r'(Q[2-8]_[01])',
            r'(BF16)',
            r'(F16)',
            r'(F32)',
        ]
        for pattern in patterns:
            match = re.search(pattern, name)
            if match:
                return match.group(1)
        return None

    @staticmethod
    def _get_bpw(quant_type: str) -> float:
        """Get bits per weight estimate."""
        if not quant_type:
            return 0.0
        quant_upper = quant_type.upper()
        if quant_upper in QUANT_BPW:
            return QUANT_BPW[quant_upper]
        for key, bpw in QUANT_BPW.items():
            if key in quant_upper or quant_upper in key:
                return bpw
        return 0.0

    @staticmethod
    def _quality_key(q: QuantInfo) -> int:
        """Sort key for quality ordering."""
        try:
            return QUANT_QUALITY_ORDER.index(q.quant_type.upper())
        except ValueError:
            return 999
