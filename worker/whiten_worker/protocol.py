"""JSONL 协议层。

规矩只有一条：**stdout 只走协议 JSON，其他一切走 stderr**。
启动时用 `take_stdout()` 把 sys.stdout 替换成 stderr，任何库里的 print 都
自动落到日志通道，不会污染协议。
"""

from __future__ import annotations

import json
import sys
from typing import Any

_REAL_STDOUT = sys.stdout


def take_stdout() -> None:
    """接管真 stdout；此后再有人 print，输出会进 stderr。"""
    global _REAL_STDOUT
    _REAL_STDOUT = sys.stdout
    sys.stdout = sys.stderr


def raw_stdout():
    """给自检用：故意往协议通道写脏数据，验证 Rust 侧不会 panic。"""
    return _REAL_STDOUT


def emit(obj: dict[str, Any]) -> None:
    _REAL_STDOUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


def ok(req_id: str, result: dict[str, Any]) -> None:
    emit({"id": req_id, "ok": True, "result": result})


def fail(req_id: str, code: str, message: str, hint: str | None = None) -> None:
    emit({"id": req_id, "ok": False, "error": {"code": code, "message": message, "hint": hint}})


def progress(req_id: str, stage: str, pct: float, detail: str | None = None) -> None:
    emit({"event": "progress", "id": req_id, "stage": stage, "pct": round(pct, 4), "detail": detail})


def log(message: str) -> None:
    sys.stderr.write(f"[whiten_worker] {message}\n")
    sys.stderr.flush()


class WorkerError(Exception):
    """带错误码的业务异常，主循环统一翻译成协议错误。"""

    def __init__(self, code: str, message: str, hint: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
