"""Utility functions"""

import hashlib
import time
from typing import Any

def hash_text(text: str) -> str:
    """Hash text"""
    return hashlib.sha256(text.encode()).hexdigest()

def get_timestamp() -> float:
    """Get current timestamp"""
    return time.time()

def format_size(bytes: int) -> str:
    """Format bytes to human readable"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes < 1024:
            return f"{bytes:.2f}{unit}"
        bytes /= 1024
    return f"{bytes:.2f}TB"
