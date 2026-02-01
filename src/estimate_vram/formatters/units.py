"""Unit formatting utilities."""


def format_bytes(size: int) -> str:
    """Format bytes as human-readable string."""
    if size == 0:
        return '0 B'
    for unit in ['B', 'KiB', 'MiB', 'GiB', 'TiB']:
        if abs(size) < 1024:
            return f'{size:.2f} {unit}'
        size /= 1024
    return f'{size:.2f} PiB'


def format_parameters(params: int) -> str:
    """Format parameter count as human-readable string."""
    if params == 0:
        return 'unknown'
    if params >= 1e12:
        return f'{params / 1e12:.2f}T'
    elif params >= 1e9:
        return f'{params / 1e9:.2f}B'
    elif params >= 1e6:
        return f'{params / 1e6:.2f}M'
    return str(params)


def format_context(ctx: int) -> str:
    """Format context size as human-readable string."""
    if ctx == 0:
        return 'unknown'
    if ctx >= 1024:
        return f'{ctx // 1024}K'
    return str(ctx)
