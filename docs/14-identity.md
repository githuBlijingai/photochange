# 阶段 11：身份一致性（ArcFace）

PLAN 的验收：同人不同图 cosine > 0.8、不同人 < 0.5、侧脸/遮挡返回 `aligned:false`
而不是假通过、13MB 权重常驻不超预算。

这一层不是"精修算子"，而是**闸门**：阶段 12 的 GPEN 修复要拿它判断"脸还是不是同一个人"，
记忆层的 `face_hash` 也要复用它。所以它只给数字与结论，不自己决定业务上该不该修。

## 1. 模型：`w600k_mbf`，13MB，随仓库走

| 项 | 值 |
|---|---|
| 文件 | `models/arcface/w600k_mbf.onnx` |
| 体积 | 13MB（GitHub 单文件上限内，入库） |
| 来源 | InsightFace `buffalo_s` 包（`v0.7` release）里的识别模型 MBF@WebFace600K |
| 运行时 | `onnxruntime`（CPU），`onnxruntime==1.32.0` 已写进 `worker/requirements.txt` |
| 输入 | `1×3×112×112`，RGB，`(x-127.5)/127.5` |
| 输出 | `1×512`，L2 归一化后点积即余弦 |

不装 `insightface` 包：它带 C 扩展，Windows + numpy 2 上编译坑多；只下 ONNX，
用 `onnxruntime` 跑。

**许可提醒**：InsightFace 的 model zoo 写明 "ALL models are available for
non-commercial research purposes only."。本仓库是公开仓库，当前按"个人/研究自用"入库；
如果以后要商用，需要向 InsightFace 取得授权，或换成许可更宽松的识别模型
（例如 Apache-2.0 的 SFace）。换模型只需改 `identity.py` 的预处理与阈值，
对齐/接口不变。

### 为什么不用 r50

试过 `buffalo_l` 的 `w600k_r50.onnx`（167MB，超 GitHub 单文件上限）。本仓库最难的
同人跨姿势样例（`retouch_example_1` vs `retouch_example_2`）：

| 模型 | 同人（同机位调色） | 同人（跨姿势+抬头） | 不同人（最高） |
|---|---|---|---|
| `w600k_mbf`（13MB，采用） | 0.9672 | **0.7248** | 0.1060 |
| `w600k_r50`（167MB） | 0.9770 | **0.7670** | 0.1250 |

r50 只把这组难样例抬高 0.04，却大 13 倍、还放不进仓库——差距来自姿态，不是权重体积。
所以按 PLAN 用 13MB 的 mbf，阈值按实测标（见第 4 节）。

## 2. 对齐：5 点相似变换，不引 scipy/skimage

`insightface` 的 `norm_crop` 用 skimage 的 Umeyama。这里在 `identity.py` 里用 numpy
自己实现（约 40 行）：

1. YuNet 取最大人脸的 5 点（左眼、右眼、鼻尖、左嘴角、右嘴角，图像坐标）；
2. 求 5 点到 ArcFace 标准 112×112 模板的**相似变换**（旋转 + 等比缩放 + 平移，4 自由度）；
3. `cv2.warpAffine` 到 112×112（`BORDER_REPLICATE`，贴边不补黑）；
4. RGB → `(x-127.5)/127.5` → NCHW → ONNX。

为什么是相似变换而不是仿射：仿射的 6 自由度会把轻微 3D 偏转放大成五官拉伸，
ArcFace 训练时见的是相似变换对齐的裁片。

## 3. 侧脸/遮挡：`aligned:false`，绝不假报通过

判 `aligned` 的顺序（任一不满足就返回 `aligned:false` + `reason`）：

| 条件 | `reason` |
|---|---|
| YuNet 检测不到脸 | `no_face` |
| 人脸短边 < 48px（112 裁片等于放大糊图） | `too_small` |
| FaceMesh 估的 `|yaw| > 45°` | `pose` |
| FaceMesh 跑不出该人脸的姿态 | `pose_unavailable` |
| 5 点形状异常 | `landmark_bad` |

`pose_unavailable` 也算"没有结论"：FaceMesh 在极端侧脸上本来就会失败，这时退回
YuNet 的粗估（`faces.pose_from_landmarks`，对侧脸明显低估）反而会假通过，所以不退回。
没有 FaceMesh 权重的机器上 identity 会一直 `degraded`——这是有意的：宁可说"测不了"。

任一侧 `aligned:false` 时返回：

```json
{"cosine": null, "aligned": false, "pass": false, "degraded": true,
 "verdict": "degraded", "reason": "pose", "failing_side": "b"}
```

调用方（阶段 12 的 restore、rt CLI、记忆层）必须把 `degraded` 当"没有结论"，
不能当通过，也不能当 0 分。

## 4. 阈值：0.72 是闸门，0.8 是同机位目标

`identity.PASS_THRESHOLD = 0.72`，与 PLAN 7.6 的 restore 硬闸门一致
（cosine < 0.72 自动回退指针）。可用 `WHITEN_IDENTITY_THRESHOLD` 覆盖（阶段 16 回标用），
Rust 不重复写死，直接用 identity 返回的 `pass` / `threshold`。实测分布：

| 图 A | 图 B | cosine | 结论 |
|---|---|---|---|
| `face_test.jpg` | `face_test_warm.jpg`（同机位调色） | **0.9672** | pass |
| `retouch_example_1.jpg` | `retouch_example_2.jpg`（同人，跨姿势+抬头） | **0.7248** | pass（贴着阈值） |
| `face_test.jpg` | `smile_cc0.jpg` | 0.1060 | fail |
| `face_test.jpg` | `retouch_example_1.jpg` | 0.1017 | fail |
| `smile_cc0.jpg` | `retouch_example_2.jpg` | 0.0284 | fail |

PLAN 的 "> 0.8" 是按同机位/相近姿势写的；移动端 ArcFace 在跨 30° 姿态时到不了 0.8
（r50 也只有 0.767）。所以代码里的**硬阈值仍是 0.72**，0.8 只当"同人同机位"的
验收目标写在测试里。阶段 16 拿真实样片回标时，如果发现 0.72 会把同人误杀，
再统一调（只改 `identity.PASS_THRESHOLD` 一处）。

## 5. `face_hash`：为记忆层准备的量化指纹

`face_hash(embedding)` = 512 维符号位打包成 128 个十六进制字符。只存哈希，不存图，
也不存 embedding。Hamming 相似度实测：

| 关系 | 符号位一致率 |
|---|---|
| 同人同机位（0.967） | 0.900 |
| 同人跨姿势（0.725） | 0.773 |
| 不同人 | 0.520 – 0.543 |

同人明显高于不同人，可以做近似索引；具体阈值等 `face_hash` 真正接进
`memory/fingerprints.json` 时再标（当前只返回，不落盘）。

## 6. 接口

### worker 方法

```json
{"method": "identity", "params": {"a": "/abs/a.jpg", "b": "/abs/b.jpg"}}
```

返回（节选）：

```json
{
  "cosine": 0.9672, "pass": true, "aligned": true, "degraded": false,
  "verdict": "pass", "threshold": 0.72, "reason": null, "failing_side": null,
  "model": "arcface/w600k_mbf.onnx", "elapsed_ms": 115,
  "a": {"aligned": true, "bbox": [208,183,146,207], "det_score": 0.909,
        "face_px": 146, "yaw": 33.9, "roll": 0.9,
        "face_hash": "…128 hex…", "embedding_dim": 512},
  "b": {"…": "同上"}
}
```

`bbox` 是 YuNet 的 `[x, y, w, h]`；`yaw/roll` 来自 FaceMesh；`face_px` 是短边。

### HTTP

`POST /identity`，请求体两个路径（都在 `samples/ sessions/ renders/` 白名单内）：

```json
{"a": "samples/face_test.jpg", "b": "samples/face_test_warm.jpg"}
```

- 检查类端点：不产生产物、不移动指针；失败（不同人）也是 HTTP 200 + `pass:false`。
- 端点不绑定会话，因此不占 PLAN 里的 60 次/会话检查额度（与 `/diff` 一致）；
  阶段 12 的 restore 内部会调同一个 worker 方法，由 restore 自己的配额管。
- 路径逃逸仍是 403；权重缺失是 503 `model_unavailable`。
- 比对走模型 worker（不是 QC 快通道），因为要加载 ArcFace 与 FaceMesh。

## 7. 常驻池

`registry.MODEL_SPECS["arcface"]`：13MB、`base_score=0.6`、`pinned=True`。
第一次 `identity` 时加载，之后 pinned 不会被 TTL/预算淘汰（D-024/D-028 的规则）。
Rust 集成测试实测 `/pool`：`arcface state=hot, pinned=true, size_mb=13`。

预热仍按评分前 3（sr/retouch/retinaface），不把 ArcFace 塞进启动预热——
13MB 首次加载约 0.1s，没必要为此改阶段 9 的预热规则。

## 8. 测试

```bash
# worker：12 项（4 项纯数学 + 8 项真权重）
cd whiten/worker && ../.venv/bin/python -m unittest tests.test_identity -v

# Rust：HTTP 端到端（真起两个 worker）
cd whiten && cargo test --test http_endpoints identity -- --nocapture
```

覆盖：

- 相似变换：单位映射、旋转/缩放/平移回收、112 输出、坏点报错；
- 同人同机位 ≥ 0.8；同人跨姿势 ≥ 0.72 且 < 0.8（把真实难度写进断言）；
- 三组不同人都 < 0.5；
- 合成侧脸（把 `face_test` 横向压到 0.72）→ `degraded`、`aligned:false`、
  `cosine:null`；遮挡（黑块盖脸）→ 同样不假通过；
- 文件不存在 → `not_found`；路径白名单外 → 403；
- `/pool` 里 arcface hot/pinned/13MB。

无权重或 `WHITEN_SKIP_MODEL_TESTS=1` 时只跑纯数学 4 项。

## 9. 已知边界

- 多脸图只比最大那张脸；"指定第几张脸"等阶段 13 收口 API 时再加。
- 侧脸判定只有合成样例（横向挤压），没有真实 90° 侧脸照片；阶段 16 标定时补拍/补样例。
- `face_hash` 还没接进记忆层（`memory/fingerprints.json` 仍只有 phash）。
- 跨年龄/浓妆/大表情的稳定性没有样例，属于阶段 16 的标定范围。
