"""worker 侧配置。只认命令行参数与环境变量，不读项目 .env（那是 Rust 的事）。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


@dataclass
class WorkerConfig:
    models_dir: Path
    device: str = "auto"
    # 常驻池默认策略，见 PLAN 7.2
    budget_mb: int = 4096
    max_resident: int = 6
    ttl_seconds: int = 900
    min_residency_seconds: int = 180
    warmup: list[str] = field(default_factory=lambda: ["sr_swin2sr", "retouch", "retinaface"])

    @classmethod
    def from_args(cls, models_dir: str, device: str) -> "WorkerConfig":
        warmup = ["sr_swin2sr", "retouch", "retinaface"]
        raw = os.environ.get("WHITEN_WARMUP", "").strip()
        if raw:
            if raw.lower() in ("off", "none", "0", "false"):
                warmup = []
            else:
                warmup = [item.strip() for item in raw.split(",") if item.strip()]
        return cls(
            models_dir=Path(models_dir).expanduser(),
            device=device,
            warmup=warmup,
            budget_mb=_env_int("WHITEN_POOL_BUDGET_MB", 4096),
            max_resident=_env_int("WHITEN_POOL_MAX_RESIDENT", 6),
            ttl_seconds=_env_int("WHITEN_POOL_TTL_SECONDS", 900),
            min_residency_seconds=_env_int("WHITEN_POOL_MIN_RESIDENCY_SECONDS", 180),
        )
