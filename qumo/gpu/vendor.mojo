"""Compile-time vendor of the target accelerator.

Mojo 1.2 removed `has_{nvidia,amd,apple}_gpu_accelerator()` from `std.sys`, and
Mojo 1.3 moved `default_accelerator()` to `max.gpu.host`. Calling it unguarded
stops the build on a host with no accelerator. Default QUMO builds must compile
on such hosts (no GPU toolchain needed), so every query is guarded by
`has_accelerator()` and `try_default_accelerator_succeeds()`: the three functions
below return False there, exactly what the removed predicates did. Import these
instead of the std predicates.
"""

from std.sys import has_accelerator
from max.gpu.host.info import default_accelerator, try_default_accelerator_succeeds


def gpu_target_is_apple() -> Bool:
    """The default accelerator of this build is an Apple GPU (Metal)."""
    comptime if has_accelerator() and try_default_accelerator_succeeds():
        return default_accelerator().is_apple_gpu()
    else:
        return False


def gpu_target_is_nvidia() -> Bool:
    """The default accelerator of this build is an NVIDIA GPU."""
    comptime if has_accelerator() and try_default_accelerator_succeeds():
        return default_accelerator().is_nvidia_gpu()
    else:
        return False


def gpu_target_is_amd() -> Bool:
    """The default accelerator of this build is an AMD GPU."""
    comptime if has_accelerator() and try_default_accelerator_succeeds():
        return default_accelerator().is_amd_gpu()
    else:
        return False
