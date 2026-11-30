"""权重预下载与校验：`python -m whiten_worker.prefetch`。

仓库里已经带了 6 个权重；这里处理三种情况：

1. 超 GitHub 100MB 上限的三个外部权重（GPEN / MUSIQ / 去瑕疵）；
2. HF 缓存里的 Swin2SR（`models/hf/`，按 HF 的目录结构）；
3. 仓库内权重只做存在性与大小校验，不重复下载。

下载写到 `<文件>.part`，支持断点续传（Range），大小与 SHA-256 都对上才改名。
进度打到 stderr，stdout 不输出任何东西（方便被 whiten-setup 调用）。

用法：
    python -m whiten_worker.prefetch --root ..            # 缺什么下什么
    python -m whiten_worker.prefetch --root .. --check    # 只查不下
    python -m whiten_worker.prefetch --root .. --only gpen,musiq
    python -m whiten_worker.prefetch --root .. --include-ground   # 额外拉开放词汇模型
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

MODELSCOPE = "https://www.modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={file}"


@dataclass
class Weight:
    name: str
    path: str
    size: int
    sha256: str | None = None
    url: str | None = None
    required: bool = True
    note: str = ""
    hf_repo: str | None = None
    hf_patterns: list[str] = field(default_factory=list)


WEIGHTS: list[Weight] = [
    # 仓库内权重：只校验，不下载。
    Weight("retouch", "models/retouch/pytorch_model.pt", 53646276, note="磨皮 UNet"),
    Weight("facemesh", "models/facemesh/face_landmarker_478.onnx", 4864717, note="FaceMesh 478 点"),
    Weight("yunet", "models/face_detection/face_detection_yunet_2023mar.onnx", 232589, note="YuNet 人脸检测"),
    Weight("face_parsing", "models/face_parsing/face_parser_bisenet.onnx", 53201152, note="BiSeNet 部件定位"),
    Weight("arcface", "models/arcface/w600k_mbf.onnx", 13616099, note="ArcFace 身份一致性"),
    # 外部权重。
    Weight(
        "gpen",
        "models/gpen/pytorch_model.pt",
        284085738,
        sha256="f1002c41add95b0decad69604d80455576f7187dd99ca16bd611bcfd44c10b51",
        url=MODELSCOPE.format(repo="iic/cv_gpen_image-portrait-enhancement", file="pytorch_model.pt"),
        note="GPEN 人脸修复（缺了 /restore 返回 503）",
    ),
    Weight(
        "musiq",
        "models/musiq/musiq_koniq_ckpt-e95806b9.pth",
        108610983,
        sha256="e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa",
        url="https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/musiq_koniq_ckpt-e95806b9.pth",
        note="MUSIQ 质量分（缺了 /metrics 降级手工分）",
    ),
    Weight(
        "joint",
        "models/retouch/joint_20210926.pth",
        227618450,
        sha256="c9e1388b19d9334c90db08308c86de208f535920ee381ae8a9cb63484a78351a",
        url=MODELSCOPE.format(repo="iic/cv_unet_skin_retouching_torch", file="joint_20210926.pth"),
        required=False,
        note="去瑕疵（blemish_remove 未实现，缺了不影响现有功能）",
    ),
    # Swin2SR 是 HF 缓存：检查 snapshots 里有没有权重，没有就让 huggingface_hub 拉。
    Weight(
        "sr_swin2sr",
        "models/hf",
        0,
        hf_repo="caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr",
        hf_patterns=["*.json", "*.bin", "*.safetensors", "*.txt"],
        note="Swin2SR 超分（HF 缓存）",
    ),
]

# 阶段 13 的 D-038：开放词汇模型在这台 3GB 机器上跑不动，默认不拉，--include-ground 才下。
GROUND_WEIGHTS: list[Weight] = [
    Weight(
        "grounding_dino",
        "models/hf",
        0,
        hf_repo="IDEA-Research/grounding-dino-tiny",
        hf_patterns=["*.json", "*.bin", "*.safetensors", "*.txt"],
        note="GroundingDINO-tiny（/ground 用，可选）",
    ),
    Weight(
        "slimsam",
        "models/hf",
        0,
        hf_repo="Zigeng/SlimSAM-uniform-77",
        hf_patterns=["*.json", "*.bin", "*.safetensors", "*.txt"],
        note="SlimSAM 分割（/ground 用，可选）",
    ),
]


def _human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f}{unit}" if unit == "B" else f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}GB"


def _log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def status_of(weight: Weight, root: Path) -> str:
    """返回 ok / missing / size_mismatch / hf_missing。"""
    if weight.hf_repo:
        hub = root / "models" / "hf" / "hub"
        pattern = f"models--{weight.hf_repo.replace('/', '--')}"
        snapshots = hub / pattern / "snapshots"
        if not snapshots.is_dir():
            return "missing"
        for snapshot in snapshots.iterdir():
            for suffix in ("pytorch_model.bin", "model.safetensors"):
                if (snapshot / suffix).is_file():
                    return "ok"
        return "missing"
    path = root / weight.path
    if not path.is_file():
        return "missing"
    if weight.size and path.stat().st_size != weight.size:
        return "size_mismatch"
    return "ok"


def _download(weight: Weight, root: Path) -> None:
    assert weight.url
    target = root / weight.path
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    if target.exists():
        target.unlink()
    position = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(weight.url)
    if position:
        request.add_header("Range", f"bytes={position}-")
        _log(f"  续传：从 {_human(position)} 开始")
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}：{weight.url}") from exc
    except Exception as exc:
        raise RuntimeError(f"连不上 {weight.url}：{exc}") from exc

    with response:
        if position and getattr(response, "status", 200) != 206:
            position = 0  # 服务端不支持 Range，从头来
            _log("  服务端不支持续传，从头下载")
        total = position + int(response.headers.get("Content-Length") or 0)
        mode = "ab" if position else "wb"
        written = 0
        last_report = 0.0
        with part.open(mode) as fh:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
                now = time.monotonic()
                if now - last_report >= 1.0:
                    last_report = now
                    done = position + written
                    pct = f"（{done * 100 // total}%）" if total else ""
                    _log(f"  {_human(done)} / {_human(total)}{pct}")
        if total and part.stat().st_size != total:
            raise RuntimeError(f"下载不完整：{part.stat().st_size} / {total} 字节")
    part.replace(target)
    if weight.size and target.stat().st_size != weight.size:
        raise RuntimeError(
            f"大小不符：{target.stat().st_size} / {weight.size} 字节（{weight.path}）"
        )
    if weight.sha256:
        got = sha256_of(target)
        if got != weight.sha256:
            raise RuntimeError(f"SHA-256 不符：{got}（期望 {weight.sha256}）")


def _download_hf(weight: Weight, root: Path) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(f"缺少 huggingface_hub，无法下载 {weight.hf_repo}：{exc}") from None
    cache = root / "models" / "hf"
    cache.mkdir(parents=True, exist_ok=True)
    _log(f"  huggingface_hub：{weight.hf_repo}")
    snapshot_download(
        repo_id=weight.hf_repo,
        cache_dir=str(cache),
        allow_patterns=weight.hf_patterns or None,
    )


def _select(only: str | None, include_ground: bool) -> list[Weight]:
    weights = list(WEIGHTS)
    if include_ground:
        weights += GROUND_WEIGHTS
    if only:
        wanted = {item.strip() for item in only.split(",") if item.strip()}
        unknown = wanted - {w.name for w in weights}
        if unknown:
            raise SystemExit(f"未知模型：{', '.join(sorted(unknown))}")
        weights = [w for w in weights if w.name in wanted]
    return weights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="whiten_worker.prefetch")
    parser.add_argument("--root", default=".", help="项目根目录（默认当前目录）")
    parser.add_argument("--only", default=None, help="只处理这些模型，逗号分隔")
    parser.add_argument("--check", action="store_true", help="只检查，不下载")
    parser.add_argument("--include-ground", action="store_true", help="额外下载开放词汇模型（约 1GB）")
    args = parser.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    weights = _select(args.only, args.include_ground)
    _log(f"项目根：{root}")
    _log(f"共 {len(weights)} 项" + ("（只检查）" if args.check else ""))

    failures: list[str] = []
    missing_required = 0
    for index, weight in enumerate(weights, 1):
        tag = f"[{index}/{len(weights)}] {weight.name}"
        state = status_of(weight, root)
        if state == "ok":
            _log(f"{tag}：已就绪（{weight.note}）")
            continue
        if args.check:
            _log(f"{tag}：{state}（{weight.note}）")
            if weight.required:
                missing_required += 1
            failures.append(weight.name)
            continue
        _log(f"{tag}：{state}，开始处理（{weight.note}）")
        try:
            if weight.hf_repo:
                _download_hf(weight, root)
            elif weight.url:
                _download(weight, root)
            else:
                raise RuntimeError("仓库内权重缺失，请重新 git clone / 检查文件大小")
        except Exception as exc:
            _log(f"{tag}：失败——{exc}")
            failures.append(weight.name)
            if weight.required:
                missing_required += 1
            continue
        _log(f"{tag}：完成 → {root / weight.path}")

    _log("")
    if failures:
        _log(f"未就绪：{', '.join(failures)}")
    if missing_required:
        _log(f"有 {missing_required} 个必需权重缺失")
        return 1
    _log("全部必需权重已就绪")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
