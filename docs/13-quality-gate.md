# 阶段 10：质量评估 + 姿态接进门禁

两件事：把 **MUSIQ**（可选）和**手工质量分**接成 `/metrics`，以及让 `/analyze`
真的用 FaceMesh 算出 yaw/roll/眼开合交给 gate——阶段 7 已经有 478 点，这里只是接线。

## 1. 质量评估：MUSIQ 可选、手工分兜底

### 设计

```
/metrics/{id}
   └─ worker quality
        ├─ pool.ensure("musiq")  → pyiqa MUSIQ（可选）
        │    失败 → degraded_reason = 具体原因，继续
        └─ qa.manual_score       → 手工分（永远有）
```

返回值里 `score` 和 `score_source` **必须一起看**：

| 字段 | 说明 |
|---|---|
| `score` | 0–100。`score_source=musiq` 时是 MUSIQ 分，否则是手工分 |
| `score_source` | `musiq` / `manual` |
| `degraded` + `degraded_reason` | 没跑成 MUSIQ 时为 true，并写清原因 |
| `manual` | 手工分、四个分量、归一化值、权重、人脸占比 |
| `musiq` | `{"score": …}` 或 `null` |

**MUSIQ 只作参考分，不作闸门**（PLAN 6.2：它对"磨皮过度"这类局部问题不敏感）。

### 手工分怎么算

四个分量，权重写死可解释（不是拍脑袋调参）：

```
score = 100 × (0.40·sharpness + 0.25·noise + 0.20·clipping + 0.15·contrast)
```

| 分量 | 来源 | 归一化 |
|---|---|---|
| sharpness | 灰度 Laplacian 方差 | 250 以上算满 |
| noise | 平坦区中值绝对偏差 | sigma 4 以下不扣分，20 扣光 |
| clipping | 高光/暗部截断比例 | 2% 扣光 |
| contrast | 灰度标准差 | 70 以上算满 |

实测：

| 图 | 手工分 | 清晰度分量 |
|---|---|---|
| `face_test.jpg` | **89.1** | 387.14 |
| 同图高斯模糊 (sigma=3) | **54.7** | 3.22 |

### MUSIQ 为什么是"可选"

按 PLAN 用 `pyiqa`。实际试装发现两个硬问题：

1. `pyiqa` 的依赖里有 `opencv-python`（**非 headless**）——会和项目的
   `opencv-python-headless` 抢同一个 `cv2`，正是我们一直在躲的那种坑；
2. `pip install --no-deps pyiqa` + `torchvision==0.29.2` 之后，
   `import torchvision` 直接报 `RuntimeError: operator torchvision::nms does not exist`
   ——这个 torch 构建（2.15.0+cpu）与 PyPI 上的 torchvision 轮子二进制不兼容。

所以按 PLAN 的风险预案降级：`qa.py` 留着 pyiqa 后端（`load()` 里动态 import），
装得上就用，装不上就手工分 + 原因。要试装的话建议**单独 venv**，别动主环境。

## 2. 姿态接进 gate

`/analyze` 现在不只是拿 bbox：有 FaceMesh 就顺便算 478 点，把 `yaw/roll/eye_open`
传给 `gate.evaluate(path, faces, pose=…)`。FaceMesh 不可用时 gate 把这两项标
`skipped` 并写原因，**不阻断**（PLAN 的风险预案：关键点降级为不阻断）。

阈值（`gate.DEFAULTS`）：`|yaw| ≤ 25°`、`|roll| ≤ 20°`、`eye_open ≥ 0.35`；
越界是 **warn**（不 reject）——偏侧的脸仍然可以磨皮/美白，只是牙齿/眼白会偏。

实测（真 FaceMesh）：

| 图 | yaw | roll | eye_open | gate 结论 |
|---|---|---|---|---|
| `face_test.jpg`（回眸约 30°） | 33.9 | 0.9 | 0.431 | warn（pose） |
| `smile_cc0.jpg`（微侧、眯眼） | -14.9 | 8.2 | 0.238 | warn（eye_open） |
| `retouch_example_1.jpg`（正脸） | -0.6 | 2.9 | 0.372 | pass |

`face_test.jpg` 是那张"帽子回眸"，33.9° 和肉眼看到的角度一致；`/analyze` 的返回里
`landmarks.points = 478`，可以直接核对点是不是真的算出来了。

## 3. 端点行为

```json
GET /metrics/{id}
{
  "image_id": "…",
  "image": "…/artifacts/02_whiten.png",
  "quality": {
    "score": 89.1, "score_source": "manual",
    "degraded": true, "degraded_reason": "pyiqa 不可用…",
    "manual": {"score": 89.1, "components": {...}, "weights": {...}, "face": {...}},
    "musiq": null, "width": 512, "height": 512
  }
}
```

- 检查类端点：只占 `checks` 额度（60/图），不动 `changes`（验收测试里有断言：
  `changes_used 0`、`checks_used 1`）。
- 评估的是**当前指针指向的产物**，不是原图。

## 4. 测试

- Python 131 项（新增 8 项）：`qa` 六项（清晰>模糊、分数有界、无 MUSIQ 降级、
  MUSIQ 推理失败回落、有 MUSIQ 时用 MUSIQ 并检查 NCHW 输入、人脸占比）、
  gate 两项（外部 pose 生效、眯眼 warn）。
- Rust 78 单测 + **18 集成**：`analyze_wires_facelandmark_pose_into_the_gate`、
  `metrics_degrades_to_manual_score_without_musiq`。

## 5. 还留在后面

- MUSIQ 装上之后要**回标**：手工分与 MUSIQ 分不是同一把尺子，阶段 16 标定时
  两者都要写进 SKILL.md 的阈值表，不能混用。
- `pose` 目前只 warn；要不要对"极端偏侧 + 牙齿/眼白"直接 reject，等阶段 16
  用真实失败样例决定。
