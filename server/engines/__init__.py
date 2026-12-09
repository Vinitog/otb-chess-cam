"""Registry and factory for pluggable server-side CV engines."""

from __future__ import annotations

from typing import Optional

from server.engines.base import BaseVisionEngine, EngineConfig, EngineStatus
from server.engines.classical_opencv import ClassicalOpenCVEngine
from server.engines.onnx_engine import ONNXSquareQueryEngine
from server.engines.yolo_stub import YoloStubEngine

ENGINE_REGISTRY: dict[str, type[BaseVisionEngine]] = {
    ClassicalOpenCVEngine.engine_id: ClassicalOpenCVEngine,
    ONNXSquareQueryEngine.engine_id: ONNXSquareQueryEngine,
    YoloStubEngine.engine_id: YoloStubEngine,
}


def list_engine_ids() -> list[str]:
    """Return all registered engine identifiers."""
    return list(ENGINE_REGISTRY.keys())


def create_engine(
    engine_id: str,
    config: Optional[EngineConfig] = None,
) -> BaseVisionEngine:
    """Instantiate a registered vision engine by id."""
    cls = ENGINE_REGISTRY.get(engine_id)
    if cls is None:
        valid = ", ".join(ENGINE_REGISTRY.keys())
        raise ValueError(f"Unknown engine '{engine_id}'. Available engines: {valid}")
    return cls(config=config)


def probe_all_engines() -> list[EngineStatus]:
    """Return status descriptors for every registered engine."""
    statuses: list[EngineStatus] = []
    for cls in ENGINE_REGISTRY.values():
        engine = cls()
        try:
            statuses.append(engine.get_status())
        finally:
            engine.dispose()
    return statuses


__all__ = [
    "BaseVisionEngine",
    "ClassicalOpenCVEngine",
    "ENGINE_REGISTRY",
    "EngineConfig",
    "EngineStatus",
    "ONNXSquareQueryEngine",
    "YoloStubEngine",
    "create_engine",
    "list_engine_ids",
    "probe_all_engines",
]
