from typing import Callable, Dict


_REGISTRY: Dict[str, Callable[[], None]] = {}


def register_benchmark(name: str, fn: Callable[[], None]) -> None:
    if name in _REGISTRY:
        raise ValueError(f"Benchmark already registered: {name}")
    _REGISTRY[name] = fn


def get_benchmarks() -> Dict[str, Callable[[], None]]:
    return dict(_REGISTRY)


