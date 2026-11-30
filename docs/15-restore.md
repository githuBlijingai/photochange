# 阶段 12：人脸修复（GPEN，agent 决定）

PLAN 的验收：`RESTORE_POLICY=agent` 时 agent 能自主发起并拿到校验结果；`off` 时返回
`restore_disabled`；只改人脸 ROI；**identity 不过自动回退指针**；gate reject 时拒绝执行。

这是唯一一个生成式算子，也是唯一一个"预置条件"多到必须由 Rust 兜底的端点：
**agent 有决策权，没有豁免权**（PLAN 8.4）。

## 1. 模型：只取 271MB 的生成器，不搬整个 1.07GB 仓库

ModelScope `iic/cv_gpen_image-portrait-enhancement` 里有一堆文件：

| 文件 | 体积 | 用不用 |
|---|---|---|
| `pytorch_model.pt`（GPEN 512 生成器） | **271MB** | **用** |
| `net_d.pt`（判别器） | 116MB | 不用（推理不碰判别器） |
| `face_detection/RetinaFace-R50.pth` | 109MB | 不用（已有 YuNet） |
| `arcface/model_ir_se50.pth` | 175MB | 不用（已有 ArcFace 身份一致性） |
| `face_quality/*.pth` | 313MB | 不用（质量分已有 MUSIQ/手工分） |
| `super_resolution/realesrnet_x2.pth` | 77MB | 不用（超分已有 Swin2SR） |

所以只下 `pytorch_model.pt`（271MB，超 GitHub 单文件上限，**不入库**）：

```bash
cd whiten
mkdir -p models/gpen
curl -L --fail -o models/gpen/pytorch_model.pt \
  "https://www.modelscope.cn/api/v1/models/iic/cv_gpen_image-portrait-enhancement/repo?Revision=master&FilePath=pytorch_model.pt"

# 核对：271MB，sha256 应为
# f1002c41add95b0decad69604d80455576f7187dd99ca16bd611bcfd44c10b51
```

首次启动会自动下载这个权重（见 [18-auto-weights.md](18-auto-weights.md)）；自动下载失败时，README 的
[手动下载的权重](../README.md#手动下载的权重) 列了命令、大小与 SHA-256。

`.gitignore` 已排除 `models/gpen/*.pt`；缺权重时 `/restore` 返回 503 `model_unavailable`，
其它功能不受影响（`/restore` 是独立端点）。

## 2. 网络结构：vendor 纯 PyTorch，不引 basicsr / facexlib

```
worker/whiten_worker/models/vendor/gpen/
  gpen.py      ModelScope 的 gpen.py（Apache-2.0），只改 import
  ops.py       FusedLeakyReLU / upfirdn2d 的纯 PyTorch 回退（stylegan2-pytorch, MIT）
  __init__.py  来源说明
```

ModelScope 原实现里 `def_lib = False` 时就走纯 Python 分支；这里只保留那条路径，
不编译 CUDA 扩展，Windows / Linux 都是同一套代码，也不需要 nvcc。

生成器 71M 参数。实测（4 核 CPU）：

| 项 | 数值 |
|---|---|
| 权重加载 | 3.6–14s（第一次含 torch import） |
| 单张 512×512 前向 | 6–12s |
| 峰值 RSS | **1496MB**（含 torch 基线） |

所以它**不进常驻池**：worker 每次 `ensure("gpen")` 后跑完立刻 `release("gpen")`，
内存峰值不留在池里。池仍按 1070MB 估算占用，`ensure` 时预算不足会按评分淘汰
非 pinned 模型（阶段 9 的规则）。

## 3. 预处理：5 点对齐 + 羽化贴回

与 ModelScope 的 `align_faces` 一致，但用阶段 11 的 Umeyama 自己实现：

1. YuNet 取所有人脸的 5 点；
2. 5 点 → 512×512 模板的相似变换。模板 = 112 点模板先补成正方形、四周各加 25%
   内边距，再缩放到 512（`restore.reference_points(512)`）；
3. `warpAffine` 裁到 512，RGB、`[-1,1]`，过 GPEN；
4. 输出贴回原图：512 的羽化 mask（矩形 26..486，两次 `GaussianBlur(101,4)`）
   用逆变换投回原图，多脸按"先到先占、后到只补空白"合并；
5. 按 `strength`（默认 0.8）与原图混合，mask 外**逐字节返回原图**。

mask 落盘成**二值**（>127 = 允许变化）。这是踩过的坑：一开始存羽化 alpha，
QC 把 0.3 的过渡带当成"mask 外"，报 5088 像素越界；QC 的语义是"允许变化的区域"，
不是混合系数。

"只改人脸 ROI"的边界就是这张 mask：对齐后的 512 头部裁片（含发际/帽子边缘、
紧构图里可能覆盖大半张图）。QC 的 `roi_outside_identical` 必须为 0，这是硬断言。

## 4. 接口：`POST /restore`

```json
{
  "image_id": "…",
  "reason": "用户说人脸糊，想修复",
  "strength": 0.8,
  "faces": [...]
}
```

| 字段 | 说明 |
|---|---|
| `reason` | **必填**，写进 `meta.json` 的产物 reason；空字符串 400 |
| `strength` | 0–1，默认 0.8，服务端钳制 |
| `faces` | 可选；不传就让 worker 用自己的 YuNet 检测 |

执行的顺序（每一步都在 Rust 侧、扣配额之前）：

1. `RESTORE_POLICY=off` → **403 `restore_disabled`**（不建会话也能返回）；
2. `reason` 为空 → 400 `bad_request`；
3. `faces == 0` 或 gate 结论 `reject` → **422 `gate_rejected`**；
4. 前置身份参照：`identity(original, current)`。任一侧不可对齐 → 422
   `identity_unavailable`；`pass=false`（当前链头已经偏离原图）→ 422 `identity_drift`；
5. 扣 `restore` 配额（同时占 1 次变更，每会话 1 次）→ 建暂存产物 → 调 worker；
6. 生成后**强制复检** `identity(original, restored)`（拿原图作参照，比"相对上一版"更严），
   并跑自动 QC；
7. identity 不过，或 QC 的 `roi_outside_identical` / `size_match` fail → **丢暂存产物、
   指针原地不动**，返回 `applied:false, rolled_back:true`（HTTP 200，数字都带上）；
8. 全过才提交产物、挂 mask、写 meta。

identity 阈值不在 Rust 重复写死：worker 的 `identity` 返回 `pass` 与 `threshold`
（`WHITEN_IDENTITY_THRESHOLD`，默认 0.72），Rust 只看结果。阶段 16 回标只改这一处。

### 回退时配额不退

生成算力已经花掉了，且 PLAN 明确"1 次/会话"是硬约束、agent 不许绕过重试。
只有 **worker 报错**（没生成出图，比如权重缺失、OOM）才 `refund_restore()` 退还。
`restore_rolls_back_when_identity_fails` 这条测试断言回退后 `restores_used=1`。

## 5. 实测

| 样例 | strength | 耗时 | mask 占比 | identity(原图 vs 修复) | QC |
|---|---|---|---|---|---|
| `face_test.jpg` | 0.8（默认） | 11.96s | 32.9% | **0.9619** | pass（roi 0） |
| `face_test.jpg` | 1.0 | 9.96s | 32.9% | **0.9494** | pass（roi 0） |
| `smile_cc0.jpg`（340×340） | 0.8 | 5.77s | 74.9% | **0.9507** | pass（roi 0） |

- 三次 `roi_outside_identical` 都是 **0**，`size_match` 保持原尺寸；
- 峰值 RSS 1496MB；
- 修复后 `/pool` 里 `gpen` 不在 `hot`（用完即释放）；
- 同会话第二次 `/restore` → 429 `quota_exceeded`。

`smile_cc0` 的 mask 占 74.9% 不是 bug：340×340 本身就是紧构图，对齐后的头部裁片
几乎盖满画面。紧构图里"只改人脸"与"整张都改"的物理边界很近，文档里写清楚，
避免以后看到大 mask 以为漏了 ROI。

## 6. 测试

```bash
# Python：几何 3 项 + 真权重 2 项（约 35s）
cd whiten/worker && ../.venv/bin/python -m unittest tests.test_restore -v

# Rust：策略、reason、gate、成功提交、身份回退、gate reject 共 5 条
cd whiten && cargo test --test http_endpoints restore -- --nocapture
```

覆盖：

- 相似变换模板的几何性质、512 羽化 mask；
- 真 GPEN：尺寸不变、mask 外逐字节一致、ROI 内有变化、identity ≥ 0.72、
  QC `roi_outside_identical=0`；
- 无人脸 → `no_face`；
- `RESTORE_POLICY=off` → 403 `restore_disabled`；
- reason 为空 → 400；无人脸 / gate reject → 422 且不扣配额；
- 成功：`applied=true`、pointer 1、`restores_used=1`、`gpen` 已释放、第二次 429；
- 身份回退：把 `WHITEN_IDENTITY_THRESHOLD` 抬到 0.99（预检 ~1.0 能过、GPEN 产物
  0.9494 过不了）→ `applied=false`、pointer 0、产物为空、配额仍为 1。

## 7. 边界与后续

- **不含超分**：ModelScope 原 pipeline 会先跑 2x RealESRNet；我们用 Swin2SR 的显式
  `/upscale`，`/restore` 只做生成式修复。小脸先超分再修复是 agent 的编排选择。
- **多脸**：worker 修所有检测到的人脸，identity 只核最大的那张（主角）。
- **不自动**：`oneclick` 不含 restore；想修复必须显式调用。
- **CPU 慢**：6–12s/张，桌面 CPU 可以接受；调用前 agent 应确认用户真的想修。
- **Windows 未实机验证**：纯 torch，无自定义扩展，风险主要在内存峰值。
- `WHITEN_IDENTITY_THRESHOLD` 是阶段 16 的回标入口，平时不要改。
