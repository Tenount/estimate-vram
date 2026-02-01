"""System hardware detection."""

import json
import re
import subprocess

from estimate_vram.models import SystemInfo


class SystemDetector:
    """Detects system hardware (RAM, GPUs)."""

    @staticmethod
    def detect() -> SystemInfo:
        """Detect system RAM and GPU information."""
        total_ram = SystemDetector._detect_ram()
        vram_list, gpu_names = SystemDetector._detect_gpu()

        return SystemInfo(
            total_ram=total_ram,
            vram_list=vram_list,
            gpu_names=gpu_names,
        )

    @staticmethod
    def _detect_ram() -> int:
        """Detect total system RAM."""
        # Linux
        try:
            with open('/proc/meminfo') as f:
                match = re.search(r'MemTotal:\s+(\d+)', f.read())
                if match:
                    return int(match.group(1)) * 1024
        except FileNotFoundError:
            pass

        # macOS
        try:
            result = subprocess.run(
                ['sysctl', '-n', 'hw.memsize'],
                capture_output=True,
                text=True,
                check=True,
            )
            return int(result.stdout.strip())
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

        return 0

    @staticmethod
    def _detect_gpu() -> tuple[list[int], list[str]]:
        """Detect GPU VRAM and names."""
        # Try NVIDIA first
        vram_list, gpu_names = SystemDetector._detect_nvidia()
        if vram_list:
            return vram_list, gpu_names

        # Try AMD
        return SystemDetector._detect_amd()

    @staticmethod
    def _detect_nvidia() -> tuple[list[int], list[str]]:
        """Detect NVIDIA GPUs using nvidia-smi."""
        vram_list: list[int] = []
        gpu_names: list[str] = []

        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.total,name', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                check=True,
            )
            for line in result.stdout.strip().splitlines():
                if line.strip():
                    parts = line.split(',', 1)
                    vram_list.append(int(parts[0].strip()) * 1024 * 1024)
                    gpu_names.append(parts[1].strip() if len(parts) > 1 else 'Unknown GPU')
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

        return vram_list, gpu_names

    @staticmethod
    def _detect_amd() -> tuple[list[int], list[str]]:
        """Detect AMD GPUs using rocm-smi."""
        vram_list: list[int] = []
        gpu_names: list[str] = []

        try:
            result = subprocess.run(
                ['rocm-smi', '--showmeminfo', 'vram', '--json'],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(result.stdout)
            for gpu_id, gpu_info in data.items():
                if 'VRAM Total Memory' in gpu_info:
                    vram_list.append(int(gpu_info['VRAM Total Memory']))
                    gpu_names.append(f'AMD GPU {gpu_id}')
        except (subprocess.CalledProcessError, FileNotFoundError, json.JSONDecodeError):
            pass

        return vram_list, gpu_names
