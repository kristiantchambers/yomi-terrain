"""Yomi-Terrain Standalone C++17 Real-Time Gameplay Runtime (`runtime/`)."""
from .engine import load_runtime_lib

__version__ = "0.3.0"
__abi_version__ = 3


def runtime_version() -> str:
    return load_runtime_lib().yomi_rt_version().decode("utf-8")


def runtime_abi_version() -> int:
    return int(load_runtime_lib().yomi_rt_abi_version())


__all__ = [
    "__version__",
    "__abi_version__",
    "load_runtime_lib",
    "runtime_version",
    "runtime_abi_version",
]
