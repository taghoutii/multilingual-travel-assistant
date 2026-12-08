"""Production model A: the backend chosen by `understanding.backend`, wrapped in RobustUnderstander.

- `qwen_gguf` (default): Qwen3-1.7B + LoRA merged and quantized (Q8_0 GGUF), llama.cpp on CPU,
  constrained decoding on; on invalid output: 1 retry, then gpt-oss-120b as fallback.
- `qwen_lora`: the same model in fp32 with transformers on CPU (adapter merged at load), same
  retry and fallback; much slower, kept for debugging.
- `gpt_oss`: gpt-oss-120b (Groq, JSON mode); 1 retry, no fallback. No local model to load.
The load time and the process memory after loading are measured, so the backends can be
compared (they appear in each turn's trace).
"""

from __future__ import annotations

import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

from travel_agent.core.api_log import ApiCallLog
from travel_agent.core.config import get_settings
from travel_agent.core.logging_setup import get_logger
from travel_agent.understanding.robust import RobustUnderstander

logger = get_logger("understanding")

Backend = Literal["qwen_gguf", "qwen_lora", "gpt_oss"]


def memory_mb() -> dict[str, float | None]:
    """Resident memory of this process now and at its peak, in MB (None if not measurable)."""
    try:
        import psutil
    except ImportError:  # psutil comes with the `ml` group
        return {"rss_mb": None, "peak_rss_mb": None}
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows
    if peak is None and sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux: KB
    return {
        "rss_mb": round(info.rss / 2**20, 1),
        "peak_rss_mb": None if peak is None else round(peak / 2**20, 1),
    }


@dataclass(frozen=True)
class BackendInfo:
    backend: str
    primary: str
    fallback: str | None
    device: str
    load_s: float
    rss_mb_after_load: float | None
    peak_rss_mb_after_load: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_understander(
    backend: Backend | None = None, call_log: ApiCallLog | None = None
) -> tuple[RobustUnderstander, BackendInfo]:
    from travel_agent.understanding.llm_api import ApiUnderstander

    cfg = get_settings().understanding
    backend = backend or cfg.backend
    start = time.perf_counter()
    if backend in ("qwen_gguf", "qwen_lora"):
        primary: Any
        if backend == "qwen_gguf":
            from travel_agent.understanding.qwen_gguf import GgufUnderstander

            primary = GgufUnderstander.from_settings()
        else:
            from travel_agent.understanding.qwen_local import QwenUnderstander

            primary = QwenUnderstander.from_settings(with_adapter=True, device="cpu")
        fallback = (
            ApiUnderstander.from_settings(cfg.fallback_role, call_log=call_log)
            if cfg.fallback_role
            else None
        )
        device = "cpu"
    else:
        primary = ApiUnderstander.from_settings(call_log=call_log)
        fallback = None
        device = "api"
    load_s = round(time.perf_counter() - start, 2)
    mem = memory_mb()
    info = BackendInfo(
        backend=backend,
        primary=primary.name,
        fallback=None if fallback is None else fallback.name,
        device=device,
        load_s=load_s,
        rss_mb_after_load=mem["rss_mb"],
        peak_rss_mb_after_load=mem["peak_rss_mb"],
    )
    logger.info(
        "understanding_backend_loaded",
        extra={"stage": "understanding", "model": primary.name, "latency_ms": load_s * 1000},
    )
    return RobustUnderstander(primary, fallback, cfg.retries), info
