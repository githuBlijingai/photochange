"""JSONL 主循环。

- 单线程：一次只处理一条请求，天然不会抢内存。
- 无会话状态：所有输入输出都是绝对路径。
- stdout 只走协议：启动即把 sys.stdout 换成 stderr。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import fingerprint, gate, hardware, imageio, loaders, protocol, qc, registry
from .config import WorkerConfig
from .models.pool import Pool
from .protocol import WorkerError

# 计划里已定义、但本阶段还没实现的方法：明确报 not_implemented，而不是 unknown_method。
PENDING_METHODS = {
    "ground",
    "oneclick",
}

Handler = Callable[["Runtime", dict[str, Any], str], dict[str, Any]]


def _peak_rss_mb() -> float | None:
    """峰值常驻内存。Linux 单位 KB，macOS 单位字节，Windows 用不到就返回 None。"""
    try:
        import resource
    except ImportError:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if os.name == "posix" and os.uname().sysname == "Darwin":
        return round(usage / 1024 / 1024, 1)
    return round(usage / 1024, 1)


class Runtime:
    def __init__(self, config: WorkerConfig):
        self.config = config
        self.device = "cpu"
        self.pool: Pool | None = None
        self.started_at = time.time()
        self._loader_map = loaders.build_loaders()

    # ---------- 生命周期 ----------

    def _require_pool(self) -> Pool:
        if self.pool is None:
            raise WorkerError("not_initialized", "worker 尚未 init", "先调用 init")
        return self.pool

    def _load(self, spec: registry.ModelSpec) -> Any:
        loader = self._loader_map.get(spec.name, loaders.stub_loader)
        return loader(spec)

    def init(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        self.device = registry.detect_device(self.config.device)
        usage_path = self.config.models_dir / "usage.json"
        self.pool = Pool(
            specs=registry.MODEL_SPECS,
            loader=self._load,
            budget_mb=self.config.budget_mb,
            max_resident=self.config.max_resident,
            ttl_seconds=self.config.ttl_seconds,
            min_residency_seconds=self.config.min_residency_seconds,
            usage_path=usage_path,
        )

        warmup: list[str] = []
        errors: list[str] = []
        # "auto"：按评分挑前 3，而不是写死名单（PLAN 7.2）。用量记录会让选择随使用变化。
        # 空列表表示**明确不预热**（WHITEN_WARMUP=off），不能回落到 auto——QC 快通道
        # 与测试都靠这个语义省掉几百 MB 与十几秒启动。
        planned = list(self.config.warmup)
        if any(name.lower() == "auto" for name in planned):
            planned = self.pool.warmup_plan(3)
            protocol.log(f"预热名单按评分选出：{planned}")
        for name in planned:
            if name not in registry.MODEL_SPECS:
                continue
            try:
                self.pool.ensure(name)
                warmup.append(name)
            except WorkerError as exc:
                # 预热失败不阻断：真正用到时会再试一次并如实报错。
                errors.append(f"{name}: {exc.message}")
                protocol.log(f"预热 {name} 失败：{exc.message}")

        protocol.log(
            f"init 完成：device={self.device} torch={registry.has_torch()} "
            f"warmup={warmup} 占用={self.pool.used_mb()}MB"
        )
        return {
            "device": self.device,
            "has_torch": registry.has_torch(),
            "models_dir": str(self.config.models_dir),
            "warmup": warmup,
            "warmup_errors": errors,
            "pool": self.pool.status(),
        }

    # ---------- 池 ----------

    def pool_status(self, _params: dict[str, Any], _req: str) -> dict[str, Any]:
        return self._require_pool().status()

    def ensure(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        name = str(params.get("model", "")).strip()
        if not name:
            raise WorkerError("bad_request", "ensure 缺少 model 参数")
        self._require_pool().ensure(name)
        return self.pool.status()  # type: ignore[union-attr]

    def release(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        name = str(params.get("model", "")).strip()
        released = self._require_pool().release(name)
        return {"released": released, "pool": self.pool.status()}  # type: ignore[union-attr]

    def pin(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        name = str(params.get("model", "")).strip()
        pinned = bool(params.get("pinned", True))
        pins = self._require_pool().pin(name, pinned)
        return {"pinned": pins}

    def pool_ttl(self, _params: dict[str, Any], _req: str) -> dict[str, Any]:
        unloaded = self._require_pool().poll_ttl()
        return {"unloaded": unloaded, "pool": self.pool.status()}  # type: ignore[union-attr]

    # ---------- 自检钩子 ----------

    def ping(self, _params: dict[str, Any], _req: str) -> dict[str, Any]:
        return {"pong": True, "uptime_seconds": round(time.time() - self.started_at, 3)}

    def selftest_dirty(self, _params: dict[str, Any], _req: str) -> dict[str, Any]:
        """往协议通道写脏行，验证 Rust 侧只记录不崩溃。"""
        protocol.raw_stdout().write("这不是 JSON\n")
        protocol.raw_stdout().flush()
        return {"dirty": True}

    def upscale(self, params: dict[str, Any], req_id: str) -> dict[str, Any]:
        """4x 超分。输入输出都必须是绝对路径，由 Rust 侧校验过。"""
        from .models import sr_swin2sr

        src_path = str(params.get("input") or "")
        dst_path = str(params.get("output") or "")
        if not src_path or not dst_path:
            raise WorkerError("bad_request", "upscale 需要 input 与 output")

        handle = self._require_pool().ensure("sr_swin2sr")
        if handle.handle and handle.handle.get("stub"):
            raise WorkerError(
                "model_unavailable",
                "超分模型未安装（当前是桩）",
                "先运行 whiten-setup deps/prefetch，确认 torch 与权重就位",
            )

        src = imageio.imread(src_path)
        result = sr_swin2sr.upscale(
            handle.handle,
            src,
            target_long_side=int(params.get("target_long_side", 2048)),
            tile=int(params.get("tile", sr_swin2sr.DEFAULT_TILE)),
            overlap=int(params.get("overlap", sr_swin2sr.DEFAULT_OVERLAP)),
            on_progress=lambda pct, detail: protocol.progress(req_id, "sr", pct, detail),
        )
        imageio.imwrite(dst_path, result["image"])
        result.pop("image")
        result["output"] = dst_path
        result["peak_memory_mb"] = _peak_rss_mb()
        return result

    def retouch(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """磨皮。faces 可由上游传入，没传就本地检测（临时 Haar）。"""
        from . import faces as face_detect
        from .models import retouch as retouch_model

        src_path = str(params.get("input") or "")
        dst_path = str(params.get("output") or "")
        if not src_path or not dst_path:
            raise WorkerError("bad_request", "retouch 需要 input 与 output")

        src = imageio.imread(src_path)
        faces_in = params.get("faces")
        if faces_in:
            faces = list(faces_in)
        else:
            faces = face_detect.detect(src)
        if not faces:
            raise WorkerError(
                "no_face",
                "未检测到人脸，无法执行磨皮",
                "换一张包含正脸的照片，或先做超分",
            )

        handle = self._require_pool().ensure("retouch")
        if handle.handle and handle.handle.get("stub"):
            raise WorkerError(
                "model_unavailable",
                "磨皮模型未安装（当前是桩）",
                "运行 whiten-setup prefetch 下载模型",
            )

        result = retouch_model.retouch(
            handle.handle,
            src,
            faces,
            degree=float(params.get("degree", retouch_model.DEFAULT_DEGREE)),
            mask_output=str(params["mask"]) if params.get("mask") else None,
        )
        imageio.imwrite(dst_path, result["image"])
        result.pop("image")
        result["output"] = dst_path
        return result

    def _float_param(self, params: dict[str, Any], key: str, default: float, method: str) -> float:
        raw = params.get(key, default)
        try:
            return float(raw)
        except (TypeError, ValueError):
            raise WorkerError("bad_request", f"{method} 的 {key} 必须是数字") from None

    def _faces_for(self, src_path: str, params: dict[str, Any], region: str) -> list[dict]:
        """上游给了就用上游的；只在需要人脸的区域内才本地检测。

        部件区域（牙齿/眼白/嘴唇）一律在**当前图**上重新检测：会话里存的人脸框
        来自原图，超分/裁剪之后坐标就对不上了，拿旧框会把 mask 画到别处。
        """
        from . import faces as face_detect

        region = (region or "").lower()
        if region in ("teeth", "eye_white", "eyewhite", "lips"):
            detected = face_detect.detect(imageio.imread(src_path))
            return detected or list(params.get("faces") or [])
        faces = params.get("faces") or []
        if faces:
            return list(faces)
        if region not in ("skin", "face"):
            return []
        return face_detect.detect(imageio.imread(src_path))

    def _facemesh_handle(self):
        """牙齿/眼白需要 FaceMesh；走常驻池，和别的模型一样可被淘汰。"""
        entry = self._require_pool().ensure("facemesh")
        handle = entry.handle
        if not handle or handle.get("stub"):
            raise WorkerError(
                "model_unavailable",
                "FaceMesh 未安装",
                "把 face_landmarker_478.onnx 放到 models/facemesh/",
            )
        return handle

    def whiten(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """美白匀肤：肤色 mask + 导向滤波 + 提亮曲线，暖光自动降强度。"""
        from . import ops

        src_path = str(params.get("input") or "")
        dst_path = str(params.get("output") or "")
        if not src_path or not dst_path:
            raise WorkerError("bad_request", "whiten 需要 input 与 output")

        region = str(params.get("region") or "skin")
        face = str(params.get("face") or "auto")
        faces = self._faces_for(src_path, params, region)
        if not faces:
            raise WorkerError(
                "no_face",
                "未检测到人脸，无法执行美白",
                "换一张包含正脸的照片；只想整体调色请用 /op 的 brighten/curve",
            )

        return ops.run(
            src_path,
            dst_path,
            "whiten",
            strength=self._float_param(params, "strength", ops.DEFAULT_WHITEN_STRENGTH, "whiten"),
            region=region,
            faces=faces,
            face=face,
            mask_output=str(params["mask"]) if params.get("mask") else None,
        )

    def op(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """局部算子统一入口：影调 / 色彩 / 质感 / 牙齿 / 眼白。"""
        from . import ops

        op_name = str(params.get("op") or "").strip().lower()
        if op_name not in ops.SUPPORTED:
            raise WorkerError(
                "not_implemented",
                f"算子 {op_name or '(空)'} 尚未实现",
                "可用：brighten curve levels contrast dodge burn saturate temperature tint hsl whiten teeth_whiten eye_brighten clarity texture sharpen denoise smooth",
            )
        src_path = str(params.get("input") or "")
        dst_path = str(params.get("output") or "")
        if not src_path or not dst_path:
            raise WorkerError("bad_request", "op 需要 input 与 output")

        default_region = {
            "whiten": "skin",
            "teeth_whiten": "teeth",
            "eye_brighten": "eye_white",
        }.get(op_name, "all")
        region = str(params.get("region") or default_region)
        face = str(params.get("face") or "auto")
        faces = self._faces_for(src_path, params, region)

        needs_facemesh = op_name in ("teeth_whiten", "eye_brighten") or region.lower() in (
            "teeth",
            "eye_white",
            "eyewhite",
            "lips",
        )
        facemesh = self._facemesh_handle() if needs_facemesh else None

        return ops.run(
            src_path,
            dst_path,
            op_name,
            strength=self._float_param(params, "strength", 0.5, "op"),
            region=region,
            faces=faces,
            face=face,
            curve=params.get("curve"),
            options=params.get("options") if isinstance(params.get("options"), dict) else None,
            mask_output=str(params["mask"]) if params.get("mask") else None,
            facemesh=facemesh,
        )

    def parse(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """人脸部件定位：返回各部件 mask 路径与覆盖率。"""
        from . import parse as face_parse

        src = str(params.get("input") or "")
        mask_dir = str(params.get("mask_dir") or "")
        if not src or not mask_dir:
            raise WorkerError("bad_request", "parse 需要 input 与 mask_dir")
        parts = params.get("parts")
        if parts is not None and not isinstance(parts, list):
            raise WorkerError("bad_request", "parts 必须是字符串数组")

        handle = self._require_pool().ensure("face_parsing").handle
        if not handle or handle.get("stub"):
            raise WorkerError(
                "model_unavailable",
                "部件定位权重未加载",
                "把 faceparser.onnx 放到 models/face_parsing/（见 docs/11）",
            )
        try:
            return face_parse.parse_parts(
                handle,
                src,
                mask_dir,
                [str(p) for p in parts] if parts else None,
            )
        except ValueError as exc:
            raise WorkerError("bad_request", str(exc), "部件名见 parse.PARTS") from exc

    def landmarks(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """FaceMesh 478 点 + 虹膜 + 姿态。阶段 10 的 gate 会用到 pose/eye_open。"""
        from . import faces as face_detect
        from . import landmarks as landmark_mod

        src_path = self._abs_path(params, "landmarks")
        img = imageio.imread(src_path)
        faces = params.get("faces") or face_detect.detect(img)
        if not faces:
            raise WorkerError(
                "no_face", "未检测到人脸，无法提取关键点", "换一张包含正脸的照片"
            )
        preds = landmark_mod.predict_faces(img, list(faces), handle=self._facemesh_handle())
        return {
            "model": "facemesh",
            "count": len(preds),
            "faces": [
                {
                    "bbox": pred["bbox"],
                    "score": pred["score"],
                    "pose": pred["pose"],
                    "points": np.round(pred["points"], 2).tolist(),
                }
                for pred in preds
            ],
        }

    def detect(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """临时人脸检测（YuNet）。阶段 10 换成 RetinaFace。"""
        from . import faces as face_detect

        src = imageio.imread(self._abs_path(params, "detect"))
        return {"faces": face_detect.detect(src), "detector": "yunet"}

    def analyze(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """门禁 + 姿态。有 FaceMesh 就把 yaw/roll/眼开合真的算出来，没有就降级。"""
        path = self._abs_path(params, "analyze")
        faces = params.get("faces") or []
        pose = params.get("pose")
        landmarks_info = None

        if pose is None and faces:
            try:
                from . import landmarks

                handle = self._require_pool().ensure("facemesh").handle
                preds = landmarks.predict_faces(imageio.imread(path), faces, handle)
                pose = preds[0]["pose"]
                landmarks_info = {
                    "faces": len(preds),
                    "pose": pose,
                    "points": len(preds[0]["points"]),
                }
            except WorkerError as exc:
                # 关键点失败不阻断门禁：pose 检查会明确写 skipped 及原因。
                protocol.log(f"FaceMesh 不可用，gate 跳过姿态检查：{exc.message}")
                landmarks_info = {"faces": 0, "error": exc.message}

        try:
            result = gate.evaluate(path, faces=faces, pose=pose)
        except FileNotFoundError:
            raise WorkerError("not_found", f"文件不存在：{path}") from None
        except Exception as exc:
            raise WorkerError("gate_failed", f"门禁执行失败：{exc}") from exc

        if landmarks_info is not None:
            result["landmarks"] = landmarks_info
        return result

    def quality(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """质量评估：MUSIQ 可用就用，不可用降级为手工分并说明原因。"""
        from . import qa

        path = self._abs_path(params, "quality")
        faces = params.get("faces")
        faces = faces if isinstance(faces, list) else None
        handle = None
        reason = None
        try:
            entry = self._require_pool().ensure("musiq")
            handle = entry.handle
            if not handle or handle.get("stub"):
                reason = "质量模型未安装（当前是桩）"
                handle = None
        except WorkerError as exc:
            reason = exc.message
            handle = None

        try:
            return qa.assess(path, faces=faces, musiq=handle, degraded_reason=reason)
        except FileNotFoundError:
            raise WorkerError("not_found", f"文件不存在：{path}") from None
        except Exception as exc:
            raise WorkerError("quality_failed", f"质量评估失败：{exc}") from exc

    def qc(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """确定性质量检查：不加载任何模型。"""
        image = self._abs_path(params, "qc")
        ref = params.get("ref")
        mask_path = params.get("mask")
        try:
            return qc.run(
                image,
                ref_path=str(ref) if ref else None,
                mask_path=str(mask_path) if mask_path else None,
                faces=params.get("faces"),
                boundaries=params.get("boundaries"),
            )
        except FileNotFoundError as exc:
            raise WorkerError("not_found", str(exc)) from None
        except Exception as exc:
            raise WorkerError("qc_failed", f"QC 执行失败：{exc}") from exc

    def diff(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        a = str(params.get("a") or "")
        b = str(params.get("b") or "")
        if not a or not b:
            raise WorkerError("bad_request", "diff 需要 a 与 b 两个路径")
        try:
            return qc.diff(a, b, str(params["mask"]) if params.get("mask") else None)
        except FileNotFoundError as exc:
            raise WorkerError("not_found", str(exc)) from None
        except Exception as exc:
            raise WorkerError("diff_failed", f"diff 执行失败：{exc}") from exc

    def identity(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """两图身份余弦。ArcFace + FaceMesh 都从常驻池取，失败不假报通过。"""
        from . import identity as identity_impl

        a = str(params.get("a") or "")
        b = str(params.get("b") or "")
        if not a or not b:
            raise WorkerError("bad_request", "identity 需要 a 与 b 两个路径")

        pool = self._require_pool()
        try:
            arcface = pool.ensure("arcface").handle
        except WorkerError as exc:
            raise WorkerError(
                exc.code,
                f"身份模型不可用：{exc.message}",
                exc.hint,
            ) from None
        # FaceMesh 只用来判偏侧；它不可用时 identity 会返回 aligned:false，
        # 而不是让整个请求失败——没有姿态就是没有结论。
        try:
            facemesh = pool.ensure("facemesh").handle
        except WorkerError as exc:
            protocol.log(f"identity：FaceMesh 不可用（{exc.message}），偏侧判定将降级")
            facemesh = None

        return identity_impl.compare(a, b, handle=arcface, facemesh_handle=facemesh)

    def restore(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """GPEN 人脸修复。用完立刻释放权重：它是 271MB 的生成式模型，不进常驻池。"""
        from . import restore as restore_impl

        input_path = self._abs_path(params, "restore")
        output = str(params.get("output") or "")
        if not output:
            raise WorkerError("bad_request", "restore 缺少 output 参数")
        mask = params.get("mask")
        strength = float(params.get("strength", 1.0))
        faces_given = params.get("faces")
        faces_given = faces_given if isinstance(faces_given, list) else None

        pool = self._require_pool()
        handle = None
        try:
            handle = pool.ensure("gpen").handle
            return restore_impl.restore(
                input_path,
                output,
                mask_path=str(mask) if mask else None,
                strength=strength,
                faces_given=faces_given,
                handle=handle,
            )
        finally:
            # 生成式模型的峰值内存不该留在池里；失败也释放。
            try:
                pool.release("gpen")
            except WorkerError:
                pass

    def preview(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """整图缩到长边 max_side 的 JPEG；不产生产物、不动指针。"""
        from . import view

        input_path = self._abs_path(params, "preview")
        output = str(params.get("output") or "")
        if not output:
            raise WorkerError("bad_request", "preview 缺少 output 参数")
        try:
            return view.preview(input_path, output, int(params.get("max_side", 1024)))
        except WorkerError:
            raise
        except Exception as exc:
            raise WorkerError("view_failed", f"生成预览失败：{exc}") from exc

    def crop(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """按人脸框裁 100% 局部图（可放大到 size）；VLM 自检用。"""
        from . import view

        input_path = self._abs_path(params, "crop")
        output = str(params.get("output") or "")
        box = params.get("box")
        if not output:
            raise WorkerError("bad_request", "crop 缺少 output 参数")
        if not isinstance(box, list) or len(box) < 4:
            raise WorkerError("bad_request", "crop 需要 box=[x,y,w,h]")
        try:
            return view.crop(
                input_path,
                output,
                [float(v) for v in box[:4]],
                margin=float(params.get("margin", 0.35)),
                size=int(params.get("size", 512)),
            )
        except WorkerError:
            raise
        except Exception as exc:
            raise WorkerError("view_failed", f"生成裁片失败：{exc}") from exc

    def _abs_path(self, params: dict[str, Any], method: str) -> str:
        raw = str(params.get("input") or "")
        if not raw:
            raise WorkerError("bad_request", f"{method} 缺少 input 参数")
        return raw

    def fingerprint(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        """算感知哈希；路径必须是绝对路径，且已由 Rust 侧校验过。"""
        path = str(params.get("input") or "")
        if not path:
            raise WorkerError("bad_request", "fingerprint 缺少 input 参数")
        try:
            return fingerprint.fingerprint_of(path)
        except FileNotFoundError:
            raise WorkerError("not_found", f"文件不存在：{path}") from None
        except Exception as exc:
            raise WorkerError("fingerprint_failed", f"计算指纹失败：{exc}") from exc

    def selftest_crash(self, _params: dict[str, Any], _req: str) -> dict[str, Any]:
        """主动崩溃，验证 Rust 侧的重启与 pending 清理。"""
        protocol.log("自检：主动退出进程")
        os._exit(7)
        return {"unreachable": True}

    def selftest_sleep(self, params: dict[str, Any], _req: str) -> dict[str, Any]:
        time.sleep(float(params.get("ms", 100)) / 1000.0)
        return {"slept_ms": params.get("ms", 100)}


HANDLERS: dict[str, Handler] = {
    "ping": Runtime.ping,
    "init": Runtime.init,
    "pool_status": Runtime.pool_status,
    "ensure": Runtime.ensure,
    "release": Runtime.release,
    "pool_pin": Runtime.pin,
    "pool_ttl": Runtime.pool_ttl,
    "upscale": Runtime.upscale,
    "retouch": Runtime.retouch,
    "whiten": Runtime.whiten,
    "op": Runtime.op,
    "parse": Runtime.parse,
    "landmarks": Runtime.landmarks,
    "detect": Runtime.detect,
    "analyze": Runtime.analyze,
    "quality": Runtime.quality,
    "qc": Runtime.qc,
    "diff": Runtime.diff,
    "identity": Runtime.identity,
    "restore": Runtime.restore,
    "preview": Runtime.preview,
    "crop": Runtime.crop,
    "fingerprint": Runtime.fingerprint,
    "_selftest_dirty": Runtime.selftest_dirty,
    "_selftest_sleep": Runtime.selftest_sleep,
    "_selftest_crash": Runtime.selftest_crash,
}


def dispatch(rt: Runtime, method: str, params: dict[str, Any], req_id: str) -> dict[str, Any] | None:
    handler = HANDLERS.get(method)
    if handler is not None:
        return handler(rt, params, req_id)
    if method in PENDING_METHODS:
        raise WorkerError(
            "not_implemented",
            f"方法 {method} 属于后续阶段，尚未实现",
            "见 PLAN 第 10 节的阶段划分",
        )
    raise WorkerError("unknown_method", f"未知方法：{method}", "见 PLAN 第 2 节的方法清单")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="whiten_worker")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    protocol.take_stdout()

    # 权重缓存固定在项目内，不污染全局 HF 缓存；已经显式设置过就不覆盖。
    models_dir = Path(args.models_dir).expanduser().resolve()
    os.environ["WHITEN_MODELS_DIR"] = str(models_dir)
    os.environ.setdefault("HF_HOME", str(models_dir / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

    protocol.log(
        f"whiten_worker 启动：models_dir={Path(args.models_dir)} device={args.device}"
    )

    cores = hardware.configure_torch_threads()
    protocol.log(f"torch 线程数 = {cores}（按物理核）")

    rt = Runtime(WorkerConfig.from_args(args.models_dir, args.device))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            protocol.log(f"收到非 JSON 行，忽略：{line[:120]}")
            continue

        req_id = str(req.get("id") or "")
        method = str(req.get("method") or "")
        params = req.get("params") or {}
        if not isinstance(params, dict):
            protocol.fail(req_id, "bad_request", "params 必须是对象")
            continue
        if not method:
            protocol.fail(req_id, "bad_request", "缺少 method")
            continue

        if method == "shutdown":
            protocol.ok(req_id, {"bye": True})
            protocol.log("收到 shutdown，退出")
            return 0

        try:
            result = dispatch(rt, method, params, req_id)
            protocol.ok(req_id, result or {})
        except WorkerError as exc:
            protocol.fail(req_id, exc.code, exc.message, exc.hint)
        except Exception as exc:  # 兜底：单条请求出错不能带走整个 worker
            protocol.log(traceback.format_exc())
            protocol.fail(req_id, "internal_error", f"{type(exc).__name__}: {exc}")

    protocol.log("stdin 关闭，worker 退出")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
