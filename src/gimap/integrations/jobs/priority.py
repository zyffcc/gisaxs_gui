"""Below normal priority for a worker process that computes for long: the desktop and other programs come first."""

from __future__ import annotations

import os
import sys


def lower_priority() -> None:
    """Give this process below normal priority (called in a worker process; a refusal changes nothing else)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            below_normal = 0x00004000
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE  # a 64-bit pseudo-handle, not an int
            kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), below_normal)
        else:
            os.nice(10)
    except (OSError, AttributeError):
        pass


__all__ = ["lower_priority"]
